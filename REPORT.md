# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
|  |  |  |  |

## 1. 전체 학습 흐름

실제 실행한 batch의 shape를 채우세요.

```text
x_batch                       (B, 784)
-> Affine 1                   (B, H)
-> ReLU                       (B, H)
-> Affine 2 / logits          (B, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (B, 10)
-> Affine 2 backward          dW2 / db2 / dx
-> ReLU backward              (B, H)
-> Affine 1 backward          dW1 / db1 / dx
-> optimizer update
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유를 설명하세요.

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape:
- `dW = x.T @ dout`이 되는 이유:
- `db`를 batch 방향으로 합산하는 이유:
- forward 입력을 저장해야 하는 이유:

### 2.2 ReLU

- forward에서 저장한 mask:
- backward에서 gradient가 0이 되는 위치와 이유:

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이:
- max-shift를 적용한 이유:
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유:
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미:

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유:
- 파라미터를 제자리에서 갱신해야 하는 이유:
- 한 미니배치에서 실행한 네 단계:

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 |  | 값과 shape |
| 초기 loss | `ln(10)`과 비교 |  | 출력층 forward |
| gradient check | 최대 상대 오차 |  | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 |  ->  | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` |  | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size |  |
| optimizer / learning rate |  |
| epochs / batch size |  |
| 파라미터 수 |  |
| 첫 epoch loss |  |
| 마지막 epoch loss |  |
| 관찰한 정확도 |  |
| 실행 시간 |  |

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| affine 역전파(dx)    | `dW`를 `dx`로 착각 | `x = [[1, 2], [3, 4]]`, shape `(2, 2)`.<br>`W`는 `(2, 3)`, `dout`은 `(2, 3)` → `dx`는 입력과 같은 `(2, 2)`여야 함. | dw 의 역할 파악 불분명         | `dW`, `db`는 저장해 optimizer가 사용. `dx`는 이전 층으로 미분값 반환. <br>테스트 코드 검증 완료. |
| relu 역전파 shape 오류 | `np.where(조건)`이 T/F 배열을 반환한다고 착각 | 비교 예시: `x = [-2, 0, 3]`.<br>`x <= 0` → `[True, True, False]`<br>`np.where(x <= 0)` → `(array([0, 1]),)` (조건을 만족하는 위치 번호) | self.mask T/F 배열 잘못 저장 | numpy.where 확인 및 self.mask 배열 print로 확인                               |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 책 <밑바닥부터 시작하는 딥러닝> | training flow, 순전파, 연쇄법칙과 역전파 이해 | 수치미분과 경사하강법을 익힌 뒤 계산 그래프를 읽고 backward 구현에 적용 | Affine, ReLU 단위 테스트 실행|
| AI | Affine gradient 구분, ReLU mask와 `np.where` 사용법 | backward를 직접 작성하고 사고 흐름 검증 | 단위 테스트 및 mask 출력 확인 |
| AI | 반복문의 벡터화, 역전파와 update의 역할 | 반복문 구현의 성능과 수치미분의 한계를 질문하고, 교재로 읽던 역전파 개념을 구현과 연결하는 데 활용 | 개념 확인|


## 7. 회고

<ul>
  <li>이제 코드와 shape으로 설명할 수 있는 개념:
    <ul>
      <li>입력층 -> 은닉층 -> 출력층으로 순전파, 역전파의 연산 과정</li>
      <li>SGD를 통한 파라미터 업데이트 과정</li>
      <li>Affine 역전파에서 bias 편미분값을 합치는 이유</li>
    </ul>
  </li>
  <li>아직 설명하기 어려운 개념:
    <ul>
      <li>Affine 계층의 역전파에서 각 행렬의 shape 변화와 전치 행렬을 사용하는 이유</li>
      <li>미니배치에서 gradient를 합산하는 것과 평균을 구하는 것의 차이</li>
    </ul>
  </li>
  <li>다시 구현한다면 먼저 확인할 것:
    <ul>
      <li>각 벡터의 shape와 반환값, 역할을 먼저 적고 시작하기.</li>
      <li>작은 입력으로 손계산한 뒤 테스트하기.</li>
    </ul>
  </li>
</ul>
