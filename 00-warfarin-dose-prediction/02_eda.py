import pandas as pd
from pathlib import Path

from pathlib import Path
import urllib.request
import pandas as pd

def load_med_data():
    path = Path("datasets/warfarin.csv")
    if not path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://raw.githubusercontent.com/djdhillxn/warfarin/master/data/warfarin.csv"
        urllib.request.urlretrieve(url, path)
    return pd.read_csv(path, encoding="utf-8-sig")

medic = load_med_data()

BASE = Path(__file__).parent

def txt_print(txt):
    print("="*80)
    print(txt)
    print("="*80)
    
df = pd.read_csv(BASE / "data" / "warfarin.csv")

rows, cols = df.shape
txt_print("데이터 크기")

print(f"행(Row) : {rows}")
print(f"열(Row) : {cols}")
print(f"모양(shape) : {df.shape}")


#데이터의 처음 5개 행을 보여준다 (주요 컬럼만)
key_cols = ["Gender", "Race", "Age", "Height (cm)", "Weight (kg)",
            "Cyp2C9 genotypes", "Therapeutic Dose of Warfarin"]
print(df[key_cols].head())

y = medic["Therapeutic Dose of Warfarin"]

print(y.isna().sum())   # 빈 값 개수 (약 173명)
print(y.describe())     # 개수, 평균, 표준편차, 최솟값, 사분위수, 최댓값
y.hist(bins=50)         # 분포 모양

#결측치 조사
#결측치가 있는 컬럼만, 많은 순으로 상위 15개
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print(f"결측치 있는 컬럼: {len(missing)}개 / 전체 {cols}개")
print(missing.head(15))

#중복된 데이터 조사
dup = df.duplicated().sum()
print(dup)

# 숫자 특성과의 상관계수
corr = medic.corr(numeric_only=True)["Therapeutic Dose of Warfarin"].drop("Therapeutic Dose of Warfarin")
print(corr.dropna().sort_values(key=abs, ascending=False).head(10).round(3))

# 유전자형별 평균 복용량 (여기서 차이가 크게 나야 주제가 성립)
print(medic.groupby("Cyp2C9 genotypes")["Therapeutic Dose of Warfarin"].agg(["mean", "count"]))