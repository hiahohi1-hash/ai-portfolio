#랜덤 포레스트 모델
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

#한글 폰트 설정
#코랩이면 아래 한 줄을 먼저 실행 (맨 앞 # 지우고)
#!apt-get install -qq fonts-nanum
import matplotlib.font_manager as fm
for f in ['/usr/share/fonts/truetype/nanum/NanumGothic.ttf']:
    try:
        fm.fontManager.addfont(f)
    except Exception:
        pass
for name in ['NanumGothic', 'Malgun Gothic', 'AppleGothic', 'Noto Sans CJK KR']:
    if name in {x.name for x in fm.fontManager.ttflist}:
        plt.rcParams['font.family'] = name
        break
plt.rcParams['axes.unicode_minus'] = False

#그래프 색과 스타일
ORANGE, AQUA, SUB, GRID = "#eb6834", "#1baf7a", "#52514e", "#e5e4e0"

def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=SUB, labelsize=9)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)

BASE = Path(__file__).parent
FIG = BASE / "figures"
FIG.mkdir(exist_ok=True)
df = pd.read_csv(BASE / "data" / "warfarin_preprocessed.csv")
print("data load sucess:)")
print(f"\n 데이터 크기: {df.shape}")

#Feature와 Label 분리
x = df.drop(columns='dose')
#라벨이 오른쪽으로 치우쳐 있어 제곱근을 씌워 학습한다
y = np.sqrt(df['dose'])
print(f'\n x: {x.shape}, y: {y.shape}')

#학습용과 테스트용으로 나눔
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42)
print(f' 학습용: {x_train.shape}, 테스트용: {x_test.shape}')

#모델 학습
model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
model.fit(x_train, y_train)
print('\n 랜덤 포레스트 학습 완료')

#예측 - 제곱해서 원래 단위(mg/주)로 되돌린다
pred = model.predict(x_test) ** 2
true = y_test.values ** 2

#성능 평가
mae = mean_absolute_error(true, pred)
rmse = root_mean_squared_error(true, pred)
r2 = r2_score(true, pred)
print('\n===== 랜덤 포레스트 성능 =====')
print(f' 평균 절대 오차(MAE) : {mae:.2f} mg/주')
print(f' 평균 제곱근 오차(RMSE): {rmse:.2f} mg/주')
print(f' 결정계수(R2)        : {r2:.3f}')

#정확도 확인 - 실제 용량의 20% 안으로 맞힌 비율
#회귀는 정확도가 없으므로 임상에서 쓰는 기준을 쓴다
within_20 = (np.abs(pred - true) <= true * 0.2).mean()
print(f' 20% 이내 적중률      : {within_20 * 100:.1f} %')

#[그래프 1] 예측값과 실제값 비교
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.scatter(true, pred, s=14, color=ORANGE, alpha=0.45, edgecolors='none')
ax.plot([0, 90], [0, 90], color=SUB, lw=1.5, ls='--')
ax.set_xlim(0, 90)
ax.set_ylim(0, 90)
ax.set_xlabel('실제 복용량 (mg/주)', color=SUB, fontsize=9)
ax.set_ylabel('예측 복용량 (mg/주)', color=SUB, fontsize=9)
ax.set_title(f'랜덤 포레스트 - 점선에 가까울수록 정확\n'
             f'평균 오차 {mae:.2f} mg/주 · 20% 적중 {within_20*100:.1f}%',
             fontsize=11, loc='left')
style(ax)
fig.tight_layout()
fig.savefig(FIG / '랜덤포레스트_1_예측정확도.png', dpi=200)
plt.close(fig)
print('\n [그래프 1] 예측 정확도 저장 완료')

#교차 검증(Cross Validation) - 5겹
kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores = -cross_val_score(model, x, y, cv=kf,
                          scoring='neg_mean_absolute_error')
print('\n===== 5겹 교차 검증 (제곱근 단위) =====')
print(' 각 겹의 오차:', np.round(scores, 3))
print(f' 평균: {scores.mean():.3f}, 표준편차: {scores.std():.3f}')

#[그래프 2] 교차 검증 겹별 오차
fig, ax = plt.subplots(figsize=(6, 3.8))
bars = ax.bar([f'{i+1}겹' for i in range(len(scores))], scores,
              color=ORANGE, width=0.55)
ax.axhline(scores.mean(), color=SUB, lw=1.5, ls='--')
ax.text(len(scores) - 0.35, scores.mean() - 0.075,
        f'평균 {scores.mean():.3f}', color=SUB, fontsize=9, ha='right')
for bar, v in zip(bars, scores):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.055, f'{v:.3f}',
            ha='center', fontsize=9)
ax.set_ylim(0, max(scores) * 1.3)
ax.set_ylabel('평균 절대 오차 (제곱근 단위)', color=SUB, fontsize=9)
ax.set_title('5겹 교차 검증 - 겹마다 값이 고르면 안정적', fontsize=11, loc='left')
style(ax)
ax.grid(axis='x', visible=False)
fig.tight_layout()
fig.savefig(FIG / '랜덤포레스트_2_교차검증.png', dpi=200)
plt.close(fig)
print(' [그래프 2] 교차 검증 저장 완료')

#특성 중요도 - 무엇이 복용량을 좌우하는가
importance = pd.Series(model.feature_importances_, index=x.columns)
importance = importance.sort_values()
print('\n===== 특성 중요도 =====')
print(importance.sort_values(ascending=False).round(3))

#[그래프 3] 특성 중요도 - 유전자 컬럼만 색을 다르게
labels = {"weight": "몸무게", "height": "키", "vkorc1": "작용 효소 유전자",
          "age": "나이", "cyp2c9": "분해 효소 유전자", "race": "인종",
          "gender": "성별", "Aspirin": "아스피린 복용",
          "Current Smoker": "흡연 여부", "Amiodarone (Cordarone)": "아미오다론 복용",
          "target_inr": "목표 혈액응고 수치",
          "Rifampin or Rifampicin": "리팜핀 복용",
          "Carbamazepine (Tegretol)": "카바마제핀 복용",
          "Phenytoin (Dilantin)": "페니토인 복용"}
top = importance.tail(10)
fig, ax = plt.subplots(figsize=(8, 4.4))
names = [labels.get(i, i) for i in top.index]
colors = [AQUA if i in ('vkorc1', 'cyp2c9') else SUB for i in top.index]
ax.barh(names, top.values, color=colors, height=0.62)
for v, n in zip(top.values, names):
    ax.text(v + 0.006, n, f'{v:.3f}', va='center', fontsize=9)
ax.set_xlim(0, max(top.values) * 1.2)
ax.set_title('복용량을 좌우하는 요인 - 초록색이 유전자', fontsize=11, loc='left')
style(ax)
ax.grid(axis='y', visible=False)
fig.tight_layout()
fig.savefig(FIG / '랜덤포레스트_3_중요도.png', dpi=200)
plt.close(fig)
print(' [그래프 3] 특성 중요도 저장 완료')

#유전자 정보를 뺐을 때와 비교
x_no_gene = x.drop(columns=['cyp2c9', 'vkorc1'])
a_train, a_test, b_train, b_test = train_test_split(
    x_no_gene, y, test_size=0.2, random_state=42)
model2 = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
model2.fit(a_train, b_train)
pred2 = model2.predict(a_test) ** 2
mae2 = mean_absolute_error(b_test.values ** 2, pred2)
print('\n===== 유전자 정보 유무 비교 =====')
print(f' 유전자 포함: {mae:.2f} mg/주')
print(f' 유전자 제외: {mae2:.2f} mg/주')
print(f' 차이       : {mae2 - mae:.2f} mg/주')

#[그래프 4] 유전자 정보의 효과 - 이 탐구의 결론 그래프
fig, ax = plt.subplots(figsize=(5.5, 4))
bars = ax.bar(['유전자 제외', '유전자 포함'], [mae2, mae],
              color=[SUB, AQUA], width=0.5)
for bar, v in zip(bars, [mae2, mae]):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.12, f'{v:.2f}',
            ha='center', fontsize=11)
ax.set_ylim(0, max(mae, mae2) * 1.25)
ax.set_ylabel('평균 절대 오차 (mg/주) - 낮을수록 좋음', color=SUB, fontsize=9)
ax.set_title(f'유전자 정보를 넣으면 오차가 {mae2 - mae:.2f} mg/주 줄어든다',
             fontsize=11, loc='left')
style(ax)
ax.grid(axis='x', visible=False)
fig.tight_layout()
fig.savefig(FIG / '랜덤포레스트_4_유전자효과.png', dpi=200)
plt.close(fig)
print(' [그래프 4] 유전자 효과 저장 완료')