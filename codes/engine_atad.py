import math
import sys
import torch
import utils
from spikingjelly.clock_driven import functional as sj_functional

def accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

def train_one_epoch(model, criterion, data_loader, optimizer, device, epoch, scaler):
    model.train(True)
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)

    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples, targets = samples.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        
        with torch.amp.autocast('cuda'):
            outputs = model(samples)
            if outputs.dim() == 3: outputs = outputs.mean(0)
            loss = criterion(outputs, targets)
            
            # --- V21 DYNAMIC VOLUME CONSTRAINT ---
            target_budget = model.module.args.target_budget if hasattr(model, 'module') else model.args.target_budget
            current_budget = model.module.current_budget if hasattr(model, 'module') else model.current_budget
            
            budget_penalty = 50.0 * ((current_budget - target_budget) ** 2)
            loss = loss + budget_penalty

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        
        sj_functional.reset_net(model) 
        torch.cuda.synchronize()
        metric_logger.update(loss=loss_value)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    metric_logger.synchronize_between_processes()
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

@torch.no_grad()
def evaluate(data_loader, model, device):
    criterion = torch.nn.CrossEntropyLoss()
    metric_logger = utils.MetricLogger(delimiter="  ")
    model.eval()

    for images, target in metric_logger.log_every(data_loader, 10, 'Test:'):
        images, target = images.to(device, non_blocking=True), target.to(device, non_blocking=True)
        with torch.amp.autocast('cuda'):
            output = model(images)
            if output.dim() == 3: output = output.mean(0) 
            loss = criterion(output, target)
            
        sj_functional.reset_net(model) 
        acc1, acc5 = accuracy(output, target, topk=(1, 5))
        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=images.shape[0])
        metric_logger.meters['acc5'].update(acc5.item(), n=images.shape[0])

    metric_logger.synchronize_between_processes()
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
