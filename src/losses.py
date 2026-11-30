# -*- coding: utf-8 -*-
"""
출력층과 손실 함수.

[학생 구현 대상]
- SoftmaxWithLoss.forward
- SoftmaxWithLoss.backward

Softmax와 Cross Entropy를 하나의 층으로 묶었습니다.
따로 미분하면 Softmax의 Jacobian이 복잡해지지만, 묶으면 gradient가 (확률 - 정답)으로 단순해집니다.
"""

import numpy as np


class SoftmaxWithLoss:
    """
    Softmax + Cross Entropy 출력층.

    forward는 모델이 낸 logits와 정답 레이블을 함께 받아 손실 하나(스칼라)를 반환합니다.
    backward는 인자를 받지 않습니다. forward에서 저장해 둔 확률과 정답만으로 gradient를
    만들 수 있기 때문입니다.
    """

    def __init__(self):
        self.y_prob = None
        self.y_true = None

    def forward(self, logits, y_true):
        """
        Args:
            logits: (batch_size, num_classes) 모델의 마지막 Affine 출력. 확률이 아닙니다.
            y_true: (batch_size,) 정답 레이블. 0~9 정수입니다.

        Returns:
            batch 평균 cross entropy 손실 (스칼라)

        구현 순서:
            1) 수치 안정성을 위해 각 행에서 그 행의 최댓값을 뺍니다.
               (그래도 softmax 결과는 수학적으로 동일합니다. 왜 그런지 생각해 보세요.)
            2) exp를 취하고 행 방향 합으로 나눠 확률을 만듭니다. 각 행의 합은 1이 됩니다.
            3) 확률을 self.y_prob에, 정답을 self.y_true에 저장합니다. backward에서 씁니다.
            4) 정답 클래스 확률의 log를 취해 부호를 바꾸고 batch 평균을 냅니다.
               log(0)을 피하려면 np.clip(확률, 1e-7, 1.0)처럼 아주 작은 하한을 둡니다.
               주의: log(확률 + 1e-7)처럼 더하는 방식은 backward 식과 미세하게 달라져
               gradient check(허용 상대 오차 1e-6)가 1e-5 수준의 오차로 실패할 수 있습니다.

        힌트: 정답 클래스 확률만 골라내려면 y_prob[np.arange(batch_size), y_true]를 씁니다.

        검증: 모든 logits가 0이면 확률이 모두 1/10이므로 손실은 ln(10) = 2.3026 이 됩니다.
        """
        # Day 1 TODO [완료] 행별 Softmax, 역전파에 쓸 값 저장, 평균 교차 엔트로피 계산
        # 행의 최댓값을 빼면 확률을 유지하면서 exp의 오버플로를 막을 수 있습니다.
        # axis=1로 클래스 방향을 계산하고, keepdims로 이미지마다 기준값 하나를 남깁니다.
        row_max = np.max(logits, axis = 1, keepdims = True)
        shifted_logits = logits - row_max
        exp_logits = np.exp(shifted_logits)
        row_sum = np.sum(exp_logits, axis = 1, keepdims = True)
        y_prob = exp_logits / row_sum

        # 역전파에서는 전체 클래스의 확률과 정답 레이블이 필요합니다.
        self.y_prob = y_prob
        self.y_true = y_true

        # 행 번호는 이미지 순서, y_true는 각 행에서 고를 정답 클래스의 열 번호입니다.
        row_indices = np.arange(y_prob.shape[0])
        correct_probs = y_prob[row_indices, y_true]
        # log(0)을 피하고, 이미지마다 -log(정답 확률)을 구한 뒤 배치 평균을 냅니다.
        safe_probs = np.clip(correct_probs, 1e-7, 1.0)
        return np.mean(-np.log(safe_probs))

    def backward(self):
        """
        Returns:
            dx: (batch_size, num_classes) 각 logits에 대한 배치 평균 손실의 기울기.

        이 과제에서는 Softmax와 교차 엔트로피를 합친 기울기 식을 사용합니다.

            dx = (예측 확률 - 정답 one-hot) / batch_size

        이미지마다 확률의 합은 1이고 정답 칸에서만 1을 빼므로,
        각 행의 기울기 합은 부동소수점 오차 범위에서 0입니다.
        """
        # Day 2 TODO [완료] 저장된 확률표를 보존하도록 복사본에서 기울기를 계산합니다.
        dx = self.y_prob.copy()
        row_indices = np.arange(dx.shape[0])

        # 이미지의 행 번호와 정답의 열 번호를 짝지어 정답 칸만 p - 1로 바꿉니다.
        dx[row_indices, self.y_true] -= 1

        # 배치 평균 손실에 맞춰 기울기도 이미지 수로 나눕니다.
        return dx / dx.shape[0]
