import numpy as np
import torch
from torch import nn
from tqdm import trange

class CP(nn.Module):
    def __init__(self, dimension, epsilon):
        super(CP, self).__init__()
        # self.alphas 是要學習的閾值向量
        self.alphas = nn.Parameter(torch.ones(dimension) * 0.5)  # 初始化為 0.5 可能比 1 更好
        self.epsilon = epsilon

    def forward(self, pseudo_data):
        # sigmoid((a-p)*1000) 是 a > p 的可微分近似
        # torch.prod 相當於對所有維度做 AND 操作
        coverage = torch.mean(
            torch.prod(torch.sigmoid((self.alphas - pseudo_data) * 1000), dim=1)
        )
        # loss: 計算的覆蓋率與目標覆蓋率 (1-epsilon) 的差距
        return torch.abs(coverage - 1 + self.epsilon)


def search_alpha(alpha_input, epsilon, epochs=500):
    pseudo_data = torch.tensor(alpha_input, dtype=torch.float32)
    dim = alpha_input.shape[-1]
    cp = CP(dim, epsilon)
    optimizer = torch.optim.Adam(cp.parameters(), lr=0.01, weight_decay=1e-4)

    # 使用 tqdm 來顯示訓練進度
    with trange(epochs, desc="Searching alpha", unit="epochs", leave=False) as pbar:
        for i in pbar:
            optimizer.zero_grad()
            loss = cp(pseudo_data)
            loss.backward()
            optimizer.step()
            # 確保 alpha 閾值在 [0, 1] 範圍內
            cp.alphas.data.clamp_(0, 1)
            pbar.set_postfix(loss=loss.item())

    return cp.alphas.detach().cpu().numpy()


class CopulaCPTS_TimeSeries:
    """
    為時間序列資料與滾動校準窗口設計的 Copula Conformal Prediction。
    (已更新以匹配您提供的 search_alpha 函數)
    """

    def _calculate_nonconformity_scores(self, y_pred, y_true):
        y_pred_mean = y_pred.mean(dim=1)
        scores = torch.abs(y_pred_mean - y_true)
        return scores.detach().cpu().numpy()

    def get_radius(self, pred_cal, true_cal, epsilon=0.1, split_ratio=0.6):
        """
        執行兩步驟校準，並回傳每個節點的預測區間半徑。
        """
        num_cal_samples, _, num_nodes = pred_cal.shape

        # 1. 將校準資料隨機分為兩組
        split_size = int(split_ratio * num_cal_samples)
        indices = np.random.permutation(num_cal_samples)
        idx1, idx2 = indices[:split_size], indices[split_size:]

        pred1, true1 = pred_cal[idx1], true_cal[idx1]
        pred2, true2 = pred_cal[idx2], true_cal[idx2]

        # 2. 計算兩組資料的 nonconformity scores
        scores1 = self._calculate_nonconformity_scores(pred1, true1)
        scores2 = self._calculate_nonconformity_scores(pred2, true2)

        # 3. 根據 scores1 的分佈，計算 scores2 的 p-values (alphas)
        alphas = np.zeros_like(scores2)
        for j in range(num_nodes):
            for i in range(scores2.shape[0]):
                alphas[i, j] = (scores1[:, j] >= scores2[i, j]).mean()

        # 4. 使用您提供的 search_alpha 函數找到閾值向量
        t_alphas = search_alpha(alphas, epsilon)  # 回傳 shape 為 [d_nodes,] 的向量

        # 5. 將每個維度的 p-value 閾值轉換為對應的 nonconformity score (半徑)
        radius = []
        num_scores1 = scores1.shape[0]
        for j in range(num_nodes):
            # 每個維度使用自己的 p-value 閾值 t_alphas[j]
            quantile_level = 1 - t_alphas[j]

            sorted_scores_j = np.sort(scores1[:, j])
            q_index = int(np.ceil(quantile_level * (num_scores1 + 1))) - 1
            q_index = np.clip(q_index, 0, num_scores1 - 1)
            radius.append(sorted_scores_j[q_index])

        return np.array(radius)

    def calculate_coverage(self, radius, y_pred_test, y_true_test):
        test_score = self._calculate_nonconformity_scores(y_pred_test.unsqueeze(0),
                                                          y_true_test.unsqueeze(0))
        return np.all(test_score.squeeze(0) <= radius)

    def calculate_interval_size(self, radius):
        return np.sum(2 * radius)