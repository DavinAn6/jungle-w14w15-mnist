# -*- coding: utf-8 -*-
"""
활성화 함수 모음.

[학생 구현 대상]
- ReLU.forward
- ReLU.backward
"""

import numpy as np


class ReLU:
    """
    ReLU(Rectified Linear Unit) 활성화 함수.

    양수는 그대로 통과시키고 음수와 0은 0으로 막습니다.
    이 비선형성이 없으면 Affine을 여러 층 쌓아도 결국 하나의 선형 변환과 같아집니다.

    forward에서 만든 mask는 backward에서 "gradient를 어느 위치로 흘릴지" 결정합니다.
    """

    def __init__(self):
        self.mask = None

    def forward(self, x):
        """
        Args:
            x: 임의 shape의 입력 배열

        Returns:
            x와 같은 shape. x > 0인 위치만 원래 값을 유지하고 나머지는 0입니다.

        주의: 입력 배열 x를 직접 수정하지 마세요. 복사한 배열을 수정해 반환합니다.
        """
        # Day 1 TODO 1 [완료] 0 이하였던 위치를 기억해 역전파에서도 그 위치의 기울기를 막습니다.
        self.mask = x <= 0

        # Day 1 TODO 2 [완료] 원본을 보존하고 복사본에서 mask가 True인 위치만 0으로 바꿉니다.
        out = x.copy()
        out[self.mask] = 0
        return out

    def backward(self, dout):
        """
        Args:
            dout: ReLU 출력에 대한 손실 기울기. 순전파 출력과 같은 shape입니다.

        Returns:
            dx: ReLU 입력에 대한 손실 기울기. 순전파 입력과 같은 shape입니다.

        순전파 입력이 음수였던 자리에서는 입력을 조금 바꿔도 출력이 0에 머뭅니다.
        입력이 정확히 0일 때도 기울기를 0으로 둡니다. 두 위치를 저장한 mask로 찾습니다.
        """
        # Day 2 TODO [완료] 뒤쪽 층에서 받은 기울기 원본을 보존합니다.
        dx = dout.copy()

        # 순전파 입력이 0 이하였던 자리만 막고 나머지 기울기는 넘깁니다.
        dx[self.mask] = 0
        return dx
