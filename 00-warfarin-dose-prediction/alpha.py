from pathlib import Path              # 파일 경로를 다루는 표준 라이브러리
import urllib.request                 # 인터넷에서 파일을 내려받는 표준 라이브러리
import pandas as pd                   # 표 형태 데이터를 다루는 라이브러리
 
def load_med_data():                              # 데이터를 내려받고 읽어오는 함수
    path = Path("datasets/warfarin.csv")          # 저장할 파일 위치를 정한다
    if not path.is_file():                        # 파일이 아직 없을 때만 내려받는다
        Path("datasets").mkdir(parents=True, exist_ok=True)   # 폴더가 없으면 만든다
        url = "https://raw.githubusercontent.com/djdhillxn/warfarin/master/data/warfarin.csv"
                                                  # 공개된 와파린 데이터 주소
        urllib.request.urlretrieve(url, path)     # 주소에서 파일을 받아 path에 저장
    return pd.read_csv(path, encoding="utf-8-sig")
                                                  # utf-8-sig : 파일 앞 보이지 않는
                                                  # 문자(BOM)를 지워 첫 열 이름이 깨지지 않게 한다
 
medic = load_med_data()               # 함수를 실행해 데이터를 변수에 담는다
print(medic.shape)                    # (행, 열) 크기 출력 -> (5701, 66)