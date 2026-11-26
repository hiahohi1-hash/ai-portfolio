import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

BASE = Path(__file__).parent
df = pd.read_csv(BASE / "data" / "warfarin_preprocessed.csv")
x = df.drop(columns='dose')
y = np.sqrt(df['dose'])
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

for depth in [3, 5, 8, 12, None]:
    model = RandomForestRegressor(n_estimators=300, max_depth=depth, random_state=42, n_jobs=-1)
    model.fit(x_train, y_train)
    train_mae = mean_absolute_error(y_train**2, model.predict(x_train)**2)
    test_mae  = mean_absolute_error(y_test**2,  model.predict(x_test)**2)
    print(f"깊이 {depth}: 학습 오차 {train_mae:.2f} / 테스트 오차 {test_mae:.2f}")