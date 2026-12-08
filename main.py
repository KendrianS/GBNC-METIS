"""
main.py -- Xia et al.'s pipeline with a selectable coarsening method (GB or METIS)
and the measurements requested by the team.

Changes compared with Xia's original main.py
  1. --coarsening {gb, metis} and --metis_ratio were added; gb_division is imported lazily.
  2. --epochs now defaults to 200 (Xia's published setting; the original default was 60).
  3. Only supernodes with a real label (!= -1) are used for train/val. Unlabeled supernodes
     stay in the graph for message passing.
  4. Indices stay on CPU, and np.array(data.y.cpu()) is used so a GPU runtime does not crash.
  5. Measurements (all printed, and also as one RESULT_JSON line for the runner script):
       - graph size reduction: nodes, edges, actual ratio, node/edge reduction
       - coarsening time
       - training time per run (mean +/- std), same definition as the partner's version
       - peak memory per run (mean +/- std): process RAM (psutil, sampled every 10 ms,
         same method as the partner's version) and peak GPU memory when a GPU is used
       - classification accuracy (mean +/- std over runs)
  The final test is still done on the ORIGINAL uncompressed graph with the true test labels,
  so accuracy is comparable across GB, METIS and Leiden.
"""
import os
import time
import json
import copy
import argparse
import threading

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from tools.split_indices import split_indices
from split_test import get_planetoid_dataset
from split_test import get_coauthor_dataset
from models.APPNP import appnp_c
from models.GAT import gat


###### Memory monitoring (process RAM, sampled in a background thread) ########
def monitor_memory(stop_event, memory_samples):
    process = psutil.Process(os.getpid())
    while not stop_event.is_set():
        memory_samples.append(process.memory_info().rss / (1024 ** 2))
        stop_event.wait(0.01)
###############################################################################


class GCN(torch.nn.Module):
    def __init__(self, args):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(args.num_features, args.hidden)
        self.conv2 = GCNConv(args.hidden, args.num_classes)

    def reset_parameters(self):
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default="cora")
    parser.add_argument('--split_data', type=str, default="normal")
    parser.add_argument('--runs', type=int, default=20)
    parser.add_argument('--models', type=str, default='GCN')
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=200)          # CHANGED: 60 -> 200
    parser.add_argument('--early_stopping', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--weight_decay', type=float, default=0.0005)
    parser.add_argument('--dropout', type=float, default=0)
    parser.add_argument('--ball_r', type=float, default=0.3)        # GB target: supernodes / nodes
    parser.add_argument('--noise', type=int, default=0)
    parser.add_argument('--K', type=int, default=10)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--coarsening', type=str, default='gb', choices=['gb', 'metis'])
    parser.add_argument('--metis_ratio', type=float, default=0.3,
                        help='METIS target: supernodes / original nodes (like ball_r for GB)')
    args = parser.parse_args()

    path = "params/"
    if not os.path.isdir(path):
        os.mkdir(path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Dataset selection (full original graph with train/val/test masks)
    if args.dataset == "physics" or args.dataset == "cs":
        data = get_coauthor_dataset(args.dataset, split=args.split_data)
    else:
        data = get_planetoid_dataset(args.dataset, split=args.split_data)

    # The coarsening function gets a COPY because it overwrites test labels with -1
    fun_data = copy.deepcopy(data)

    # ---------------- Graph coarsening (timed) ----------------
    t0 = time.perf_counter()
    if args.coarsening == 'metis':
        from metis_division import metis_division
        new_data = metis_division(fun_data, args)
        target_ratio = args.metis_ratio
    else:
        from gb_division import gb_division
        new_data = gb_division(fun_data, args)
        target_ratio = args.ball_r
    coarsen_time = time.perf_counter() - t0

    # ---------------- Graph size reduction ----------------
    original_nodes = data.num_nodes
    coarsened_nodes = len(new_data['gb_labels'])
    original_edges = int(data.edge_index.size(1))
    coarse_edges = int(new_data['adj'].shape[1])        # adj is a [2, E] edge index
    actual_ratio = coarsened_nodes / original_nodes
    node_reduction = (1 - actual_ratio) * 100
    edge_reduction = (original_edges - coarse_edges) / original_edges * 100

    print("Method:", args.coarsening.upper(), "| Dataset:", args.dataset)
    print("Original nodes:", original_nodes)
    print("Coarsened nodes:", coarsened_nodes)
    print("Target coarsening ratio:", target_ratio)
    print(f"Actual coarsening ratio: {actual_ratio:.4f}")
    print(f"Node reduction: {node_reduction:.2f}%")
    print(f"Edges: {original_edges} -> {coarse_edges} (edge reduction {edge_reduction:.2f}%)")
    print(f"Coarsening time: {coarsen_time:.2f}s")

    data = data.to(device)
    args.num_classes = len(set(np.array(data.y.cpu())))
    args.gb_labels = new_data['gb_labels']
    features = torch.from_numpy(new_data['gb_features'])
    args.num_features = len(features[0])

    if args.models == 'GCN':
        model = GCN(args).to(device)
    elif args.models == 'APPNP':
        model = appnp_c(args).to(device)
    elif args.models == 'GAT':
        model = gat(args).to(device)
    else:
        print("worng models!")
        exit(0)

    all_acc = []
    all_training_times = []
    all_peak_memory = []        # process RAM (MiB)
    all_peak_gpu = []           # GPU memory (MiB), only when a GPU is used

    # ---------------- Training: `runs` runs, new random split of the supernodes each time ----------------
    for i in range(args.runs):
        # Only supernodes with a real label can be train/val (label -1 = made only of test nodes)
        labeled_idx = np.where(new_data['gb_labels'] != -1)[0]
        train_pos, val_pos = split_indices(list(range(len(labeled_idx))), 20, ways="random")
        train_index = torch.from_numpy(labeled_idx[np.asarray(train_pos)])
        val_index = torch.from_numpy(labeled_idx[np.asarray(val_pos)])

        new_data['train_mask'] = torch.zeros(len(new_data['gb_labels']), dtype=torch.bool)
        new_data['val_mask'] = torch.zeros(len(new_data['gb_labels']), dtype=torch.bool)
        new_data['train_mask'][train_index] = True
        new_data['val_mask'][val_index] = True
        new_features = features.to(torch.float).to(device)
        new_adj = torch.from_numpy(new_data['adj']).to(torch.int64).to(device)
        new_labels = torch.from_numpy(new_data['gb_labels']).to(torch.int64).to(device)
        new_data['train_mask'] = new_data['train_mask'].to(device)
        new_data['val_mask'] = new_data['val_mask'].to(device)

        model.reset_parameters()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        best_val_loss = float('inf')
        val_loss_history = []

        # ----- start training time and memory measurements -----
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        memory_samples = []
        stop_event = threading.Event()
        memory_thread = threading.Thread(target=monitor_memory,
                                         args=(stop_event, memory_samples), daemon=True)
        memory_thread.start()
        training_start = time.perf_counter()

        for epoch in range(args.epochs):
            model.train()
            optimizer.zero_grad()
            out = model(new_features, new_adj)
            loss = F.nll_loss(out[new_data['train_mask']], new_labels[new_data['train_mask']])
            loss.backward()
            optimizer.step()
            model.eval()
            pred = model(new_features, new_adj)
            val_loss = F.nll_loss(pred[new_data['val_mask']], new_labels[new_data['val_mask']]).item()
            if val_loss < best_val_loss and epoch > args.epochs // 2:
                best_val_loss = val_loss
                torch.save(model.state_dict(), path + 'checkpoint-best-acc.pkl')
            val_loss_history.append(val_loss)
            if args.early_stopping > 0 and epoch > args.epochs // 2:
                tmp = torch.tensor(val_loss_history[-(args.early_stopping + 1):-1])
                if val_loss > tmp.mean().item():
                    break

        # ----- end training time and memory measurements -----
        if device.type == "cuda":
            torch.cuda.synchronize()
        training_end = time.perf_counter()
        stop_event.set()
        memory_thread.join()
        memory_samples.append(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2))

        peak_memory = max(memory_samples)
        all_peak_memory.append(peak_memory)
        training_time = training_end - training_start
        all_training_times.append(training_time)
        if device.type == "cuda":
            all_peak_gpu.append(torch.cuda.max_memory_allocated() / (1024 ** 2))

        print(f"Run {i + 1}: training time {training_time:.4f}s | peak RAM {peak_memory:.2f} MiB")

        # FINAL TEST on the ORIGINAL uncompressed graph with the true test labels
        model.load_state_dict(torch.load(path + 'checkpoint-best-acc.pkl'))
        model.eval()
        pred = model(data.x, data.edge_index).max(1)[1]
        test_acc = int(pred[data.test_mask].eq(data.y[data.test_mask]).sum().item()) / int(data.test_mask.sum())
        print(test_acc)
        all_acc.append(test_acc)

    # ---------------- Summary ----------------
    print('ave_acc: {:.4f}'.format(np.mean(all_acc)), '+/- {:.4f}'.format(np.std(all_acc)))
    print(f"Average training time: {np.mean(all_training_times):.4f} seconds")
    print(f"Training time std: {np.std(all_training_times):.4f} seconds")
    print(f"Average peak memory: {np.mean(all_peak_memory):.2f} MiB")
    print(f"Peak memory std: {np.std(all_peak_memory):.2f} MiB")
    if all_peak_gpu:
        print(f"Average peak GPU memory: {np.mean(all_peak_gpu):.2f} MiB")

    # One machine-readable line for run_experiments.py
    result = {
        "dataset": args.dataset,
        "method": args.coarsening.upper(),
        "epochs": args.epochs,
        "target_ratio": target_ratio,
        "original_nodes": original_nodes,
        "supernodes": coarsened_nodes,
        "actual_ratio": round(actual_ratio, 4),
        "node_reduction_pct": round(node_reduction, 2),
        "original_edges": original_edges,
        "coarse_edges": coarse_edges,
        "edge_reduction_pct": round(edge_reduction, 2),
        "coarsening_time_s": round(coarsen_time, 2),
        "mean_acc": round(float(np.mean(all_acc)), 4),
        "std_acc": round(float(np.std(all_acc)), 4),
        "train_time_mean_s": round(float(np.mean(all_training_times)), 4),
        "train_time_std_s": round(float(np.std(all_training_times)), 4),
        "peak_ram_mean_mib": round(float(np.mean(all_peak_memory)), 2),
        "peak_ram_std_mib": round(float(np.std(all_peak_memory)), 2),
        "peak_gpu_mean_mib": round(float(np.mean(all_peak_gpu)), 2) if all_peak_gpu else None,
    }
    print("RESULT_JSON " + json.dumps(result))


if __name__ == '__main__':
    main()
