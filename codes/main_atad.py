import argparse, json, random, math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import utils
from datasets import build_dataset
from engine_atad import train_one_epoch, evaluate
import model_atad as TANet

def get_args_parser():
    p = argparse.ArgumentParser('Level-5 Autonomous Constrained SNN', add_help=False)
    p.add_argument('--dataset', default='CIFAR-10', type=str)
    p.add_argument('--batch-size', default=64, type=int)
    p.add_argument('--epochs', default=5, type=int)
    p.add_argument('--T', default=4, type=int)
    p.add_argument('--lr', type=float, default=0.1)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--graph-model', type=str, default='WS')
    p.add_argument('--channels', type=int, default=96)
    p.add_argument('--nodes', type=int, default=32)
    p.add_argument('--K', type=int, default=4)
    p.add_argument('--P', type=float, default=0.75)
    p.add_argument('--skip-ratio', type=float, default=0.25)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--no-skip', action='store_true')
    p.add_argument('--every-node-dropout', action='store_true')
    
    # 100% Parameter-Free: trsn-lr removed.
    p.add_argument('--neuron-type', type=str, default='LIF')
    p.add_argument('--tau', type=float, default=3.0)
    p.add_argument('--data-path', default='/kaggle/working/data', type=str)
    p.add_argument('--save-path', default='./output', type=str)
    p.add_argument('--seed', default=2026, type=int)
    p.add_argument('--graph-seed', default=2026, type=int)
    p.add_argument('--random-seed', default=2026, type=int)
    p.add_argument('--local_rank', type=int, default=0)
    p.add_argument('--dist_url', default='env://')
    return p

def main(args):
    utils.init_distributed_mode(args)
    device = torch.device('cuda')
    train_set, val_set, num_classes = build_dataset(args)
    num_tasks = utils.get_world_size()
    global_rank = utils.get_rank()

    train_sampler = torch.utils.data.DistributedSampler(train_set, num_replicas=num_tasks, rank=global_rank, shuffle=True) if args.distributed else torch.utils.data.RandomSampler(train_set)
    val_sampler = torch.utils.data.DistributedSampler(val_set, num_replicas=num_tasks, rank=global_rank, shuffle=False) if args.distributed else torch.utils.data.SequentialSampler(val_set)

    train_data_loader = torch.utils.data.DataLoader(train_set, sampler=train_sampler, batch_size=args.batch_size, num_workers=4, pin_memory=True, drop_last=True)
    val_data_loader = torch.utils.data.DataLoader(val_set, sampler=val_sampler, batch_size=args.batch_size, num_workers=4, pin_memory=True, drop_last=False)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(args.random_seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model = TANet.Tiny(args, num_classes=num_classes)
    model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.to(device)
    model_without_ddp = model

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
        model_without_ddp = model.module

    args.lr = args.lr * args.batch_size * utils.get_world_size() / 64.0
    
    # 4-Parameter Autonomous Optimizer (Alpha, Beta, Mu, Base_Rate) synced directly to args.lr
    w_params = [p for n, p in model_without_ddp.named_parameters() if 'raw_alpha' not in n and 'raw_beta' not in n and 'raw_mu' not in n and 'raw_base_rate' not in n]
    optimizer = torch.optim.SGD([
        {'params': w_params},
        {'params': [model_without_ddp.raw_alpha, model_without_ddp.raw_beta, model_without_ddp.raw_mu, model_without_ddp.raw_base_rate], 'lr': args.lr, 'weight_decay': 0.0}
    ], lr=args.lr, weight_decay=args.weight_decay, momentum=0.9)
        
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    loss_scaler = torch.amp.GradScaler('cuda')
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
        
    max_accuracy = 0.0
    for epoch in range(args.epochs):
        if hasattr(train_sampler, 'set_epoch'):
            train_sampler.set_epoch(epoch)
            
        train_stats = train_one_epoch(model, criterion, train_data_loader, optimizer, device, epoch, loss_scaler)
        scheduler.step()
        test_stats = evaluate(val_data_loader, model, device)

        if utils.is_main_process():
            budget = model_without_ddp.current_budget.item()
            print(f"Epoch [{epoch+1}] | Acc: {test_stats['acc1']:.1f}% | Alpha: {model_without_ddp.current_alpha.item():.4f} | Beta: {model_without_ddp.current_beta.item():.4f} | Mu: {model_without_ddp.current_mu.item():.4f} | Ceiling: {model_without_ddp.current_base_rate.item():.4f} | Budget: {budget:.4f}")

        if max_accuracy < test_stats['acc1']:
            max_accuracy = test_stats['acc1']
            if args.save_path:
                utils.save_on_master({
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'epoch': epoch,
                }, Path(args.save_path) / 'best_checkpoint.pth')

if __name__ == '__main__':
    parser = argparse.ArgumentParser('Level-5 Autonomous Constrained SNN', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.save_path:
        Path(args.save_path).mkdir(parents=True, exist_ok=True)
    main(args)
