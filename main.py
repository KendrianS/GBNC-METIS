"""
main.py  --  Xia et al.'s pipeline, adapted so METIS can replace Granular-Ball coarsening.

  [UNCHANGED]  identical to Xia's original main.py
  [ADDED]      new lines that do not exist in the original
  [CHANGED]    a line/block that exists in the original but was modified
  (the comment shows what the ORIGINAL did, and why it changed)

Summary of Changes Compared to the Original main.py
1. Changed the import: gb_division is no longer imported at the beginning.

2. Added two new arguments: --coarsening lets you choose between GB and METIS, while --metis_ratio controls the METIS reduction ratio.

3. Added timing: The coarsening process is now timed, and you can choose to use metis_division instead of gb_division.

4. Fixed how supernodes are selected: Training and validation supernodes are now chosen only from nodes that have labels (label != -1). Unlabeled supernodes (made up of test nodes) are still kept in the graph so they can pass information to other nodes.

5. Fixed a GPU issue: The masks now use CPU indices instead of GPU indices, preventing errors when working with CPU tensors.

6. Fixed class counting: Changed np.array(data.y) to np.array(data.y.cpu()) so class counts can be calculated even when the data is on the GPU.

7. Added performance measurements: The code now tracks coarsening time, graph size reduction, training and evaluation time, and peak GPU memory usage.
What Stayed the Same?
The main GCN model and training process were not changed. The training loop, early stopping, checkpointing, and final testing all work the same way.

The final test is still performed on the original, uncompressed graph using data.test_mask.

I can also turn this into a shorter version for a presentation slide or code walkthrough.
"""

import os
import time          # [ADDED] needed for the timing measurements
import argparse
# [CHANGED] ORIGINAL had:  from gb_division import gb_division   (here, at the top)
#           It is now imported lazily inside main(), only when --coarsening gb is chosen.
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
import numpy as np
from tools.split_indices import split_indices
from split_test import get_planetoid_dataset
from split_test import get_coauthor_dataset
from models.APPNP import appnp_c
from models.GAT import gat
import copy


# [UNCHANGED] GCN model is the same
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
        x = F.dropout(x,training= self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)


def main():
    # Parameter settings
    # [UNCHANGED] all the original arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default="cora")
    parser.add_argument('--split_data', type=str, default="normal")
    parser.add_argument('--runs', type=int, default=20)
    parser.add_argument('--models', type=str, default='GCN')
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--early_stopping', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--weight_decay', type=float, default=0.0005)
    parser.add_argument('--dropout', type=float, default=0)
    parser.add_argument('--ball_r', type=float, default=0.3)   # GB only: supernodes / nodes
    parser.add_argument('--noise', type=int, default=0)
    parser.add_argument('--K', type=int, default=10)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--heads', type=int, default=8)
    # [ADDED] choose which coarsening method to use ('gb' reproduces Xia's baseline)
    parser.add_argument('--coarsening', type=str, default='gb', choices=['gb', 'metis'])
    # [ADDED] METIS target size: supernodes / original nodes (the METIS equivalent of ball_r)
    parser.add_argument('--metis_ratio', type=float, default=0.3,
                        help='supernodes / original nodes for METIS (like ball_r for GB)')

    args = parser.parse_args()
    path = "params/"
    if not os.path.isdir(path):
        os.mkdir(path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # [ADDED] reset the GPU memory counter so the peak reported at the end covers only this run
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    # Dataset selection  [UNCHANGED]
    # Loads the full original graph with train/val/test masks (60/20/20 split).
    if args.dataset == "physics" or args.dataset == "cs":
        dataset = get_coauthor_dataset(args.dataset, split=args.split_data)
    else:
        dataset = get_planetoid_dataset(args.dataset, split=args.split_data)

    data = dataset
    # [UNCHANGED] The coarsening function gets a COPY, because it overwrites test labels with -1.
    # `data` keeps the true labels and is what the final test uses.
    fun_data = copy.deepcopy(data)

    # Graph coarsening
    # [CHANGED] ORIGINAL:
    #     new_data = gb_division(fun_data, args)
    # NEW: the method is selectable, and the step is timed. Both functions take (data, args)
    # and return the same dict: {'gb_labels', 'adj', 'gb_features'}, so everything after this
    # point works for either method.
    t0 = time.perf_counter()                                  # [ADDED] timer start
    if args.coarsening == 'metis':
        from metis_division import metis_division             # [ADDED] new file (METIS method)
        new_data = metis_division(fun_data, args)
    else:
        from gb_division import gb_division                   # moved here from the top of the file
        new_data = gb_division(fun_data, args)
    coarsen_time = time.perf_counter() - t0                   # [ADDED] timer end
    # [ADDED] report graph size reduction and coarsening time
    print('coarsening time: {:.2f}s | {} -> {} nodes (reduction {:.1f}x)'.format(
        coarsen_time, data.num_nodes, len(new_data['gb_labels']),
        data.num_nodes / len(new_data['gb_labels'])))

    data = data.to(device)
    # [CHANGED] ORIGINAL:  args.num_classes = len(set(np.array(data.y)))
    # NEW: .cpu() added. Once `data` is on the GPU, np.array() on a CUDA tensor raises an error.
    args.num_classes = len(set(np.array(data.y.cpu())))
    args.gb_labels = new_data['gb_labels']                    # [UNCHANGED]
    features = torch.from_numpy(new_data['gb_features'])      # [UNCHANGED] supernode features
    args.num_features = len(features[0])                      # [UNCHANGED]

    # [UNCHANGED] model selection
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
    train_start = time.perf_counter()    # [ADDED] timer for training + testing across all runs

    # Training: 20 runs, each with a new random train/val split of the SUPERNODES
    for i in range(args.runs):
        # [CHANGED] ORIGINAL:
        #     train_list, val_list = split_indices(list(range(len(new_data['gb_labels']))), 20, ways="random")
        #     train_index = torch.tensor(train_list).to(device)
        #     val_index = torch.tensor(val_list).to(device)
        # The original split ALL supernodes. That is a problem here: supernodes made only of test
        # nodes have label -1, and training on -1 would crash the loss or corrupt it.
        # NEW: split only supernodes that have a real label. Label -1 supernodes are never
        # train/val, but they remain in the graph (new_adj, new_features) for message passing.
        labeled_idx = np.where(new_data['gb_labels'] != -1)[0]
        # Split positions 0..L-1 (works whether split_indices returns values or positions),
        # then map back to real supernode ids with labeled_idx[...].
        train_pos, val_pos = split_indices(list(range(len(labeled_idx))), 20, ways="random")
        # [CHANGED] indices stay on CPU. ORIGINAL moved them to the GPU with .to(device), then
        # indexed a CPU mask with them, which raises an error on a GPU runtime.
        train_index = torch.from_numpy(labeled_idx[np.asarray(train_pos)])
        val_index = torch.from_numpy(labeled_idx[np.asarray(val_pos)])

        # [UNCHANGED] build boolean masks over the supernodes (on CPU; moved to device below)
        new_data['train_mask'] = torch.zeros(len(new_data['gb_labels']), dtype=torch.bool)
        new_data['val_mask'] = torch.zeros(len(new_data['gb_labels']), dtype=torch.bool)
        new_data['train_mask'][train_index] = True
        new_data['val_mask'][val_index] = True
        # [UNCHANGED] convert the coarsened graph to tensors and move everything to the device
        new_features = features.to(torch.float)
        new_adj = torch.from_numpy(new_data['adj']).to(torch.int64)
        new_labels = torch.from_numpy(new_data['gb_labels']).to(torch.int64)
        new_features = new_features.to(device)
        new_adj = new_adj.to(device)
        new_labels = new_labels.to(device)
        new_data['train_mask'] = new_data['train_mask'].to(device)
        new_data['val_mask'] = new_data['val_mask'].to(device)

        # [UNCHANGED] everything below to the end of the epoch loop is Xia's training code:
        # train on the coarsened graph, validate on held-out supernodes, early stopping,
        # and save the best checkpoint.
        model.reset_parameters()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        best_val_loss = float('inf')
        val_loss_history = []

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

        # [UNCHANGED] FINAL TEST: load the best model, run it on the ORIGINAL uncompressed graph
        # (data.x, data.edge_index) and score it on the original test nodes with their true labels.
        # This is why test accuracy is comparable across GB, METIS, and Leiden.
        model.load_state_dict(torch.load(path + 'checkpoint-best-acc.pkl'))
        model.eval()
        pred = model(data.x, data.edge_index).max(1)[1]
        test_acc = int(pred[data.test_mask].eq(data.y[data.test_mask]).sum().item()) / int(data.test_mask.sum())
        print(test_acc)
        all_acc.append(test_acc)

    # [ADDED] timing for the whole training + testing section
    train_time = time.perf_counter() - train_start
    # [UNCHANGED] mean accuracy +/- std over the runs
    print('ave_acc: {:.4f}'.format(np.mean(all_acc)), '+/- {:.4f}'.format(np.std(all_acc)))
    # [ADDED] these two lines are parsed by the results-table script, so keep the wording
    print('total train+eval time ({} runs): {:.2f}s'.format(args.runs, train_time))
    if device.type == 'cuda':
        print('peak GPU memory: {:.1f} MB'.format(torch.cuda.max_memory_allocated() / 1024 ** 2))

if __name__ == '__main__':

    main()
