#데이터 전처리
import pandas as pd
from pathlib import Path
BASE = Path(__file__).parent
#문자형->>수치형으로 변환
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv(BASE / "data" / "warfarin.csv", encoding="utf-8-sig")
print("data load sucess:)")
print(f"\n 데이터 크기: {df.shape}")

#긴 컬럼명 줄이기 - 유전자 컬럼 이름이 너무 길다
df = df.rename(columns={
    "Cyp2C9 genotypes": "cyp2c9",
    "VKORC1 genotype: -1639 G>A (3673); chr16:31015190; rs9923231; C/T": "vkorc1",
    "Therapeutic Dose of Warfarin": "dose",
    "Height (cm)": "height",
    "Weight (kg)": "weight",
    "Gender": "gender",
    "Race": "race",
    "Age": "age",
    "Target INR": "target_inr",
})

#완전히 빈 컬럼 삭제 (Unnamed: 63~65)
df = df.dropna(axis=1, how='all')
print(f'\n 빈 컬럼 삭제 후: {df.shape}')

#라벨(dose)이 없는 행 삭제 - 정답이 없으면 학습에 못 쓴다
print(f'\n dose 결측치: {df["dose"].isnull().sum()}')
df = df.dropna(subset=['dose'])
print(f' dose 결측치 행 삭제 후: {df.shape}')

#age 처리 - "60 - 69" 형태의 문자열이므로 앞 두 글자를 숫자로 바꾼다
df['age'] = df['age'].str[:2].astype(float)
age_median = df['age'].median()
print(f'\n age 중앙값:{age_median}')
df['age'] = df['age'].fillna(age_median)
print(' age 결측치 처리 완료')
print(' 남은 결측치:', df['age'].isnull().sum())

#height, weight 처리 - 수치형, 이상치 있음 - 중앙값 median
for col in ['height', 'weight']:
    col_median = df[col].median()
    print(f'\n {col} 중앙값:{col_median}')
    df[col] = df[col].fillna(col_median)
    print(f' {col} 결측치 처리 완료')
    print(' 남은 결측치:', df[col].isnull().sum())

#target_inr 처리 - 수치형 - 중앙값
inr_median = df['target_inr'].median()
print(f'\n target_inr 중앙값:{inr_median}')
df['target_inr'] = df['target_inr'].fillna(inr_median)
print(' target_inr 결측치 처리 완료')

#gender, race, cyp2c9, vkorc1 처리 - 문자형 - 최빈값 mode
for col in ['gender', 'race', 'cyp2c9', 'vkorc1']:
    mode = df[col].mode()[0]
    print(f'\n {col} 최빈값:{mode}')
    df[col] = df[col].fillna(mode)
    print(f' {col} 결측치 처리 완료')
    print(' 남은 결측치:', df[col].isnull().sum())

#같이 먹는 약 - 0/1 컬럼, 비어 있으면 안 먹은 것으로 보고 0
drug_columns = [
    "Amiodarone (Cordarone)",
    "Carbamazepine (Tegretol)",
    "Phenytoin (Dilantin)",
    "Rifampin or Rifampicin",
    "Aspirin",
    "Current Smoker",
]
df[drug_columns] = df[drug_columns].fillna(0)
print('\n 약 복용 컬럼 결측치 처리 완료')

#사용할 컬럼만 남기기
# ----------------------------------------------------------
# 이번 프로젝트에서 사용하는 컬럼
#
# age, height, weight : 체격과 나이에 따라 용량이 달라진다
# gender, race        : 인구집단별 차이
# cyp2c9              : 와파린을 분해하는 효소 유전자
# vkorc1              : 와파린이 작용하는 효소 유전자
# target_inr          : 의사가 목표로 잡은 혈액 응고 수치
# 약 복용 컬럼          : 와파린과 상호작용하는 약들
#
# 반대로 빼는 컬럼
# PharmGKB Subject ID                          : 환자 번호, 예측에 도움 안 됨
# INR on Reported Therapeutic Dose of Warfarin : Data Leakage (복용 후 측정값)
# Subject Reached Stable Dose of Warfarin      : Data Leakage (결과를 알려준다)
# 나머지 유전자 검사 컬럼들                      : 결측치가 너무 많다
# ----------------------------------------------------------

use_columns = ['age', 'height', 'weight', 'gender', 'race',
               'cyp2c9', 'vkorc1', 'target_inr'] + drug_columns + ['dose']

df = df[use_columns]
print('\n 남은 컬럼:')
print(df.columns)

#라벨 인코딩: 문자형-> 수치형
encoder = LabelEncoder()
for col in ['gender', 'race', 'cyp2c9', 'vkorc1']:
    df[col] = encoder.fit_transform(df[col])
    print(f'{col} encoding complete')
    print(df[col].head())

#Feature와 Label 분리
x = df.drop(columns='dose')
print(x.columns, x.shape)
y = df['dose']
print(y.shape)

# 전처리 된 데이터 저장 하기
df.to_csv(
    BASE / "data" / "warfarin_preprocessed.csv",
    index=False
    )
print('저장완료')