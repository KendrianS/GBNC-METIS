import numpy as np
import scipy.sparse as sp
import pymetis


def metis_division(data, args):
    """
    Groups the original graph into smaller groups called supernodes.

    Each supernode represents a group of connected nodes.

    data: The original graph (features, labels, edges, and test mask).
    args: Contains the METIS reduction ratio.

    Returns:
        gb_labels: The label assigned to each supernode.
        adj: The connections between supernodes.
        gb_features: The average features of the nodes in each supernode.
    """
    N = data.num_nodes
    x = data.x.cpu().numpy()
    y = data.y.cpu().numpy().copy()           # Copy labels so the original data stays unchanged
    test_mask = data.test_mask.cpu().numpy().astype(bool)
    edge_index = data.edge_index.cpu().numpy()

    # 1. Create the adjacency matrix
    # Build a matrix that shows which nodes are connected.
    # Make sure connections go both ways, remove self-loops, and use simple binary values (connected or not connected)
    # Keep all nodes, including test nodes, in the graph
    A = sp.coo_matrix((np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])),
                      shape=(N, N)).tocsr()
    A = A + A.T
    A = A - sp.diags(A.diagonal())            # Remove connections from a node to itself
    A.eliminate_zeros()
    A.data = np.ones_like(A.data)            # Set all connections to 1
    A.sort_indices()

    # 2. METIS partitioning
    # Divide the graph into smaller groups using METIS
    # Set the target number of supernodes based on the reduction ratio
    # This helps keep the METIS and GB methods comparable in size

    target = max(2, min(N, int(args.metis_ratio * N)))
    requested = target
    xadj, adjncy = A.indptr.tolist(), A.indices.tolist()

    # METIS might create empty groups, so try again with more groups
    # until we get close to the number of supernodes we want
    for _ in range(6):
        _, membership = pymetis.part_graph(requested, xadj=xadj, adjncy=adjncy)
        part = np.asarray(membership, dtype=np.int64)
        P = len(np.unique(part))
        if P >= target or requested >= N:
            break
        requested = min(N, int(requested * target / P) + 1)

    # Give each group a clean label starting from 0.
    # This also removes any empty groups.
    _, part = np.unique(part, return_inverse=True)
    P = int(part.max()) + 1

    # 3. Supernode features = mean of member node features
    # Calculate the features for each supernode
    # Find the average feature values of all nodes in each group
    # Each group is now represented by one average feature vector
    M = sp.csr_matrix((np.ones(N), (part, np.arange(N))), shape=(P, N))
    sizes = np.asarray(M.sum(axis=1)).ravel()
    gb_features = np.asarray(M @ x) / sizes[:, None]
    gb_features = gb_features.astype(np.float32)

    # 4. Supernode labels
    # Assign a label to each supernode
    # Use majority voting to decide the label of each group.
    # Ignore test nodes when deciding the label.
    # If a group has no labeled nodes, assign it -1.
    y_masked = y.copy()
    y_masked[test_mask] = -1
    num_classes = int(y.max()) + 1

    labeled = y_masked != -1
    counts = np.zeros((P, num_classes), dtype=np.int64)
    np.add.at(counts, (part[labeled], y_masked[labeled]), 1)

    gb_labels = np.where(counts.sum(axis=1) > 0, counts.argmax(axis=1), -1).astype(np.int64)
     # If there is a tie, choose the class with the lowest number.

  
    # 5. Supernode graph
    # Create connections between the supernodes
    # Connect two supernodes if at least one node from each group was connected in the original graph
    # Remove connections within the same group and avoid duplicateS
    src, dst = part[edge_index[0]], part[edge_index[1]]
    keep = src != dst                                         # Remove connections within the same group
    src, dst = src[keep], dst[keep]
    both = np.concatenate([src * P + dst, dst * P + src])     # Make connections go both ways
    keys = np.unique(both)                                    # Remove duplicate connections
    adj = np.vstack((keys // P, keys % P)).astype(np.int64)   # Store the new supernode connections
    # 6. Summary of the results
    # Show how much the graph was reduced
    # How many connections remain
    # How many supernodes do not have a label
    print(f"[METIS] nodes: {N} -> supernodes: {P} "
          f"({P / N:.1%} of original) | supernode edges: {adj.shape[1]} "
          f"(original: {edge_index.shape[1]}) | unlabeled supernodes: {(gb_labels == -1).sum()}")

    return {'gb_labels': gb_labels, 'adj': adj, 'gb_features': gb_features}
