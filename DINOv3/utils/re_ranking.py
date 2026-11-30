"""k-reciprocal re-ranking with the optional camera-aware extensions of CA-Jaccard.

* k-reciprocal encoding: Zhong et al., "Re-ranking Person Re-identification with
  k-reciprocal Encoding", CVPR 2017.
* CA-Jaccard: Chen et al., "CA-Jaccard: Camera-aware Jaccard Distance for Person
  Re-identification", CVPR 2024.
  - CKRNNs: k-reciprocal neighbours searched separately among same-camera (k1_intra)
    and other-camera (k1_inter) samples, then merged.
  - CLQE: local query expansion over k2_intra same-camera + k2_inter other-camera neighbours.

Port of the authors' test-time implementation
(https://github.com/chenyiyuu/CA-Jaccard, caj/utils/rerank.py). With ckrnns=False and
clqe=False it is the original k-reciprocal re-ranking.

Inputs are SQUARED Euclidean distance matrices (2 - 2*cos for L2-normalised features),
as in the reference code.
"""
import numpy as np


def k_reciprocal_neigh(initial_rank, i, k1):
    forward_k_neigh_index = initial_rank[i, :k1 + 1]
    backward_k_neigh_index = initial_rank[forward_k_neigh_index, :k1 + 1]
    fi = np.where(backward_k_neigh_index == i)[0]
    return forward_k_neigh_index[fi]


def re_ranking(q_g_dist, q_q_dist, g_g_dist, k1=20, k2=6, lambda_value=0.3,
               cams=None, ckrnns=False, k1_intra=3, k1_inter=30,
               clqe=False, k2_intra=3, k2_inter=3):
    """Return the re-ranked query-gallery distance matrix [num_query, num_gallery].

    cams: camera ids of [queries..., gallery...] (required for ckrnns / clqe).
    """
    query_num = q_g_dist.shape[0]
    all_num = query_num + q_g_dist.shape[1]
    if all_num < 4:  # nothing to re-rank
        return q_g_dist.astype(np.float32)

    # neighbourhood sizes cannot exceed the number of samples (small class groups)
    kmax = all_num - 3
    k1 = int(max(1, min(k1, kmax)))
    k1_intra = int(max(1, min(k1_intra, kmax)))
    k1_inter = int(max(1, min(k1_inter, kmax)))
    k2 = int(max(1, min(k2, all_num)))
    k2_intra = int(max(1, min(k2_intra, kmax)))
    k2_inter = int(max(1, min(k2_inter, kmax)))

    original_dist = np.concatenate(
        [np.concatenate([q_q_dist, q_g_dist], axis=1),
         np.concatenate([q_g_dist.T, g_g_dist], axis=1)],
        axis=0)
    original_dist = np.power(original_dist, 2).astype(np.float32)
    original_dist = np.transpose(original_dist / np.maximum(np.max(original_dist, axis=0), 1e-12))
    V = np.zeros_like(original_dist, dtype=np.float32)
    initial_rank = np.argsort(original_dist).astype(np.int32)

    if ckrnns or clqe:
        if cams is None:
            raise ValueError("Camera-aware re-ranking needs the camera ids")
        cams = np.asarray(cams).reshape(-1)
        assert len(cams) == all_num
        cam_mask = cams.reshape(-1, 1) == cams.reshape(1, -1)
        inter_rank = np.argpartition(original_dist + 999.0 * cam_mask,
                                     range(max(k1_inter, k2_inter) + 2))
        intra_rank = np.argpartition(original_dist + 999.0 * (~cam_mask),
                                     range(max(k1_intra, k2_intra) + 2))

    if ckrnns:
        nn_inter = [k_reciprocal_neigh(inter_rank, i, k1_inter) for i in range(all_num)]
        nn_intra = [k_reciprocal_neigh(intra_rank, i, k1_intra) for i in range(all_num)]

    for i in range(all_num):
        if ckrnns:
            k_reciprocal_expansion_index = np.append(nn_intra[i], nn_inter[i])
        else:
            k_reciprocal_index = k_reciprocal_neigh(initial_rank, i, k1)
            k_reciprocal_expansion_index = k_reciprocal_index
            for candidate in k_reciprocal_index:
                candidate_k_reciprocal_index = k_reciprocal_neigh(
                    initial_rank, candidate, int(np.around(k1 / 2.)))
                if len(np.intersect1d(candidate_k_reciprocal_index, k_reciprocal_index)) > \
                        2. / 3 * len(candidate_k_reciprocal_index):
                    k_reciprocal_expansion_index = np.append(
                        k_reciprocal_expansion_index, candidate_k_reciprocal_index)
        k_reciprocal_expansion_index = np.unique(k_reciprocal_expansion_index)
        weight = np.exp(-original_dist[i, k_reciprocal_expansion_index])
        V[i, k_reciprocal_expansion_index] = weight / np.sum(weight)

    original_dist = original_dist[:query_num, ]

    # local query expansion (LQE) / camera-aware LQE (CLQE)
    if clqe or k2 != 1:
        V_qe = np.zeros_like(V, dtype=np.float32)
        for i in range(all_num):
            if clqe:
                k2nn = np.append(intra_rank[i, :k2_intra], inter_rank[i, :k2_inter])
            else:
                k2nn = initial_rank[i, :k2]
            V_qe[i, :] = np.mean(V[k2nn, :], axis=0)
        V = V_qe
        del V_qe
    del initial_rank

    invIndex = [np.where(V[:, i] != 0)[0] for i in range(all_num)]
    jaccard_dist = np.zeros_like(original_dist, dtype=np.float32)
    for i in range(query_num):
        temp_min = np.zeros(shape=[1, all_num], dtype=np.float32)
        indNonZero = np.where(V[i, :] != 0)[0]
        indImages = [invIndex[ind] for ind in indNonZero]
        for j in range(len(indNonZero)):
            temp_min[0, indImages[j]] = temp_min[0, indImages[j]] + \
                np.minimum(V[i, indNonZero[j]], V[indImages[j], indNonZero[j]])
        jaccard_dist[i] = 1 - temp_min / (2. - temp_min)

    final_dist = jaccard_dist * (1 - lambda_value) + original_dist * lambda_value
    return final_dist[:query_num, query_num:].astype(np.float32)
