import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import os
from spikingjelly.clock_driven import neuron, surrogate, functional
from graph import get_graph_info, get_skip_graph, get_spatiotemporal_skip_graph, build_graph, save_graph, load_graph

class depthwise_separable_conv_3x3(nn.Module):
    def __init__(self, nin, nout, stride):
        super(depthwise_separable_conv_3x3, self).__init__()
        self.depthwise = nn.Conv2d(nin, nin, kernel_size=3, stride=stride, padding=1, groups=nin)
        self.pointwise = nn.Conv2d(nin, nout, kernel_size=1)
    def forward(self, x):
        out = self.depthwise(x)
        out = self.pointwise(out)
        return out

class SCN(nn.Module):
    def __init__(self, inplanes, outplanes, neuron_type, tau, stride=1):
        super(SCN, self).__init__()
        self.conv = depthwise_separable_conv_3x3(inplanes, outplanes, stride)
        self.bn = nn.BatchNorm2d(outplanes)
        self.sn = neuron.MultiStepLIFNode(surrogate_function=surrogate.ATan(), detach_reset=True, v_reset=0., tau=tau, decay_input=False)
    def forward(self, x):
        return self.sn(x)

class Node_OP(nn.Module):
    def __init__(self, Node, inplanes, outplanes, neuron_type, tau, every_node_dropout):
        super(Node_OP, self).__init__()
        self.is_input_node = Node.type == 0
        self.every_node_dropout = every_node_dropout
        
        if self.is_input_node:
            self.scn = SCN(inplanes, outplanes, neuron_type, tau, stride=2)
        else:
            self.scn = SCN(outplanes, outplanes, neuron_type, tau, stride=1)

    def forward(self, input_data, p_i):
        if isinstance(input_data, list):
            l = len(input_data)
            out = sum(input_data) / math.sqrt(l)
        else:
            out = input_data
            
        out = self.scn.forward(out)
        
        if self.every_node_dropout and self.training and p_i > 0.0:
            mask_shape = (1, *out.shape[1:])
            p_safe = torch.clamp(p_i, 1e-7, 1.0 - 1e-7)
            u = torch.clamp(torch.rand(mask_shape, device=out.device), 1e-7, 1.0 - 1e-7)
            logit_keep = torch.log(1.0 - p_safe) - torch.log(p_safe)
            noise_logit = torch.log(u) - torch.log(1.0 - u)
            soft_mask = torch.sigmoid((logit_keep + noise_logit) / 0.1)
            mask = (soft_mask > 0.5).float().detach() - soft_mask.detach() + soft_mask
            out = out * mask / (1.0 - p_safe)
            
        out = functional.seq_to_ann_forward(out, self.scn.conv)
        out = functional.seq_to_ann_forward(out, self.scn.bn)
        return out

class StageBlock(nn.Module):
    def __init__(self, graph, inplanes, outplanes, neuron_type, tau, no_skip, skip_ratio, every_node_dropout, graph_model='WS'):
        super(StageBlock, self).__init__()
        self.nodes, self.input_nodes, self.output_nodes = get_graph_info(graph)
        
        in_degrees = {i: len(node.inputs) for i, node in enumerate(self.nodes)}
        out_degrees = {i: 0 for i in range(len(self.nodes))}
        for node in self.nodes:
            for in_node in node.inputs:
                out_degrees[in_node] += 1
                
        importance = {i: in_degrees[i] + out_degrees[i] for i in range(len(self.nodes))}
        unique_sorted = sorted(list(set(importance.values())))
        rank_dict = {val: idx + 1 for idx, val in enumerate(unique_sorted)}
        min_rank, max_rank = 1, len(unique_sorted)
        
        self.ranks = {}
        for id in range(len(self.nodes)):
            self.ranks[id] = 1.0 if max_rank == min_rank else (rank_dict[importance[id]] - min_rank) / (max_rank - min_rank)
            
        self.nodeop = nn.ModuleList([Node_OP(node, inplanes, outplanes, neuron_type, tau, every_node_dropout) for node in self.nodes])
        self.no_skip = no_skip
        if not self.no_skip:
            self.skip_graph = get_skip_graph(self.nodes, self.input_nodes, self.output_nodes, skip_ratio)

    def forward(self, x, alpha, beta, mu, base_rate):
        results = {}
        for id in self.input_nodes:
            norm_imp = 1.0 / (1.0 + torch.exp(-beta * (self.ranks[id] - mu)))
            p_i = base_rate * torch.pow(1.0 - norm_imp, alpha)
            results[id] = self.nodeop[id](x, p_i)
            
        for id, node in enumerate(self.nodes):
            if id not in self.input_nodes:
                inputs = [results[_id] for _id in node.inputs]
                if not self.no_skip:
                    for _id in self.skip_graph.get(id, []):
                        inputs.append(F.pad(results[_id][:-1], pad=(0, 0, 0, 0, 0, 0, 0, 0, 1, 0), mode='constant', value=0))
                
                norm_imp = 1.0 / (1.0 + torch.exp(-beta * (self.ranks[id] - mu)))
                p_i = base_rate * torch.pow(1.0 - norm_imp, alpha)
                results[id] = self.nodeop[id](inputs, p_i)
                
        result = sum([results[id] for id in self.output_nodes]) / len(self.output_nodes)
        return result

class Tiny(nn.Module):
    def __init__(self, args, num_classes=10):
        super(Tiny, self).__init__()
        print('Building TANet-Tiny V25 (100% Parameter-Free Heterogeneity-Aware)!')
        self.args = args 
        self.T = args.T
        self.channels = args.channels
        
        self.raw_alpha = nn.Parameter(torch.tensor([math.log(1.0)]))
        # 1. Linear Gradient Fix: Raw Beta initialized strictly to 1e-4
        self.raw_beta = nn.Parameter(torch.tensor([1e-4])) 
        
        g3 = load_graph(os.path.join(args.save_path, 'conv3.yaml')) if args.resume else build_graph(args.nodes, args)
        if not args.resume: save_graph(g3, os.path.join(args.save_path, 'conv3.yaml'))
        self.conv3 = StageBlock(g3, args.channels, args.channels * 2, args.neuron_type, args.tau, args.no_skip, args.skip_ratio, args.every_node_dropout, args.graph_model)
        
        # 2. Pure Percolation Theory (The Anchor)
        in_degrees = [len(node.inputs) for node in self.conv3.nodes]
        k_mean = sum(in_degrees) / len(in_degrees)
        k_sq_mean = sum(d**2 for d in in_degrees) / len(in_degrees)
        
        kappa = (k_sq_mean / k_mean) if k_mean > 0 else 0
        if kappa <= 1.0:
            f_c = 0.0 
        else:
            f_c = max(0.0, 1.0 - (1.0 / (kappa - 1.0)))
            
        target_budget = f_c / 2.0 
        self.args.target_budget = target_budget 
        self.target_budget = target_budget 
        self.f_c = f_c
        
        self.raw_base_rate = nn.Parameter(torch.tensor([min(1.0, f_c)]))
        
        # 3. Heterogeneity-Aware Gradient Throttling
        k_std = math.sqrt(sum((d - k_mean)**2 for d in in_degrees) / max(1, len(in_degrees)))
        cv = k_std / k_mean if k_mean > 0 else 0.0
        throttle_factor = min(1.0, max(0.1, cv * 5.0))
        self.throttle_factor = throttle_factor
        
        # Register autonomous hooks
        self.raw_alpha.register_hook(lambda grad: grad * self.throttle_factor)
        self.raw_beta.register_hook(lambda grad: grad * self.throttle_factor)
        self.raw_base_rate.register_hook(lambda grad: grad * self.throttle_factor)

        # Bisection Search for initial Mu
        ranks = torch.tensor(list(self.conv3.ranks.values()))
        low, high = 0.0, 1.0
        
        for _ in range(30):
            mid = (low + high) / 2.0
            norm_imp = 1.0 / (1.0 + torch.exp(-10.0 * (ranks - mid))) 
            budget = torch.mean(min(1.0, f_c) * (1.0 - norm_imp)).item()
            if budget > target_budget:
                high = mid 
            else:
                low = mid   
                
        self.raw_mu = nn.Parameter(torch.tensor([mid]))
        self.raw_mu.register_hook(lambda grad: grad * self.throttle_factor)
        
        print(f"[*] Complete Automation Achieved (V25):")
        print(f"    - Theoretical Breaking Point (f_c): {f_c*100:.2f}%")
        print(f"    - Target Budget Anchored At: {target_budget*100:.2f}%")
        print(f"    - Graph Coefficient of Variation (CV): {cv:.4f}")
        print(f"    - Autonomous Gradient Throttle: {throttle_factor:.4f}x")
        print(f"    - Start States -> Base Rate: {min(1.0, f_c)*100:.2f}% | Mu: {mid:.4f}")

        self.conv1 = nn.Conv2d(3, args.channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(args.channels)
        self.sn1 = neuron.MultiStepLIFNode(surrogate_function=surrogate.ATan(), detach_reset=True, v_reset=0., tau=args.tau, decay_input=False)
        self.sn2 = neuron.MultiStepLIFNode(surrogate_function=surrogate.ATan(), detach_reset=True, v_reset=0., tau=args.tau, decay_input=False)
        self.sn = neuron.MultiStepLIFNode(surrogate_function=surrogate.ATan(), detach_reset=True, v_reset=0., tau=args.tau, decay_input=False)
        self.conv2 = nn.Conv2d(args.channels, args.channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(args.channels)
        
        g4 = load_graph(os.path.join(args.save_path, 'conv4.yaml')) if args.resume else build_graph(args.nodes, args)
        if not args.resume: save_graph(g4, os.path.join(args.save_path, 'conv4.yaml'))
        self.conv4 = StageBlock(g4, args.channels * 2, args.channels * 4, args.neuron_type, args.tau, args.no_skip, args.skip_ratio, args.every_node_dropout, args.graph_model)
        
        self.conv = nn.Conv2d(args.channels * 4, 1280, kernel_size=1)
        self.bn = nn.BatchNorm2d(1280)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(1280, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))

    @property
    def current_alpha(self): return torch.exp(self.raw_alpha)
        
    @property
    def current_beta(self): return torch.abs(self.raw_beta)
        
    @property
    def current_mu(self): return torch.clamp(self.raw_mu, 0.0, 1.0)
    
    @property
    def current_base_rate(self): 
        # 4. Capacity Preservation Bound: Ceiling mathematically clamped to f_c
        return torch.clamp(self.raw_base_rate, min=self.target_budget, max=self.f_c)

    @property
    def current_budget(self):
        ranks = torch.tensor(list(self.conv3.ranks.values()), device=self.raw_beta.device)
        norm_imp = 1.0 / (1.0 + torch.exp(-self.current_beta * (ranks - self.current_mu)))
        return torch.mean(self.current_base_rate * torch.pow(1.0 - norm_imp, self.current_alpha))

    def forward(self, x):
        alpha, beta, mu, base_rate = self.current_alpha, self.current_beta, self.current_mu, self.current_base_rate
        
        x = self.conv1(x)
        x = self.bn1(x)
        x = x.unsqueeze(0).repeat(self.T, 1, 1, 1, 1)
        x = self.sn1(x)
        
        x = functional.seq_to_ann_forward(x, self.conv2)
        x = functional.seq_to_ann_forward(x, self.bn2)
        
        x = self.conv3(x, alpha, beta, mu, base_rate)
        x = self.conv4(x, alpha, beta, mu, base_rate)
        x = self.sn2(x)

        x = functional.seq_to_ann_forward(x, self.conv)
        x = functional.seq_to_ann_forward(x, self.bn)
        x = self.sn(x)

        x = functional.seq_to_ann_forward(x, self.avgpool)
        x = x.view(x.size(0), x.size(1), -1)
        x = functional.seq_to_ann_forward(x, self.fc)
        return x
