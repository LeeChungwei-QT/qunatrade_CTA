import pandas as pd
import numpy as np


# 讀取資料
data = pd.read_csv('data.csv', dtype={'Seccode':object})
data = data.sort_values(by=['TxDate','Seccode','BTime']).reset_index(drop=True)


# 1. 請計算每個標的每分鐘漲跌幅，並找出最大單日報酬波動度的ETF是哪支、發生在哪天?  (考驗基本時間序處理、樞紐計算、條件篩選)
etf_minute_change = data[data['Seccode'].str[0:2]=='00'].pivot(index=['TxDate','ETime'], columns='Seccode', values='Px_C').pct_change(1)
etf_daily_volatility = etf_minute_change.groupby('TxDate').std()
max_date, max_etf = etf_daily_volatility.stack().idxmax()

print(f"Answer1:最大單日波動度的ETF是:{max_etf}，發生在:{max_date}")


# 2. 請建立各指數、報酬指數的日內布林通道，中軌:20MA、上下軌:加減2倍Sigma(近20分鐘價格波動度)，並給定一個function，input日期及指數代號，return指數當日穿越上下布林通道的情形(上穿上布林?次、下穿下布林?次)。  (考驗技術指標計算、基本函式撰寫)  
def BBands_Cross_Statement(date, seccode):
    price_high = pd.Series(index_minute_pxh.loc[date][seccode].values)
    price_low = pd.Series(index_minute_pxl.loc[date][seccode].values)
    upper = pd.Series(upper_bband.loc[date][seccode].values)
    lower = pd.Series(lower_bband.loc[date][seccode].values) 
    across_upper = (price_high > upper) & (price_high.shift(1) < upper.shift(1))   # 上穿上布林
    across_lower = (price_low < lower) & (price_low.shift(1) > lower.shift(1))     # 下穿下布林   
    return sum(across_upper), sum(across_lower)

index_minute_price = data[data['Seccode'].str[0]=='I'][['TxDate','Seccode','ETime','Px_C']].pivot(index=['TxDate','ETime'], columns='Seccode', values='Px_C').replace(0,np.nan).ffill() 
index_minute_pxh = data[data['Seccode'].str[0]=='I'][['TxDate','Seccode','ETime','Px_H']].pivot(index=['TxDate','ETime'], columns='Seccode', values='Px_H').replace(0,np.nan).ffill() 
index_minute_pxl = data[data['Seccode'].str[0]=='I'][['TxDate','Seccode','ETime','Px_L']].pivot(index=['TxDate','ETime'], columns='Seccode', values='Px_L').replace(0,np.nan).ffill() 

mid_bband = index_minute_price.groupby('TxDate').rolling(20).mean()
sigma = index_minute_price.groupby('TxDate').rolling(20).std()
upper_bband = mid_bband + sigma*2
lower_bband = mid_bband - sigma*2

print("Answer2:上穿上軌、下穿下軌次數 {}".format(BBands_Cross_Statement('2024-04-01','IX0001')))


# 3. 請計算四檔類股近月期貨與其對應指數的正逆價差點數，並以指數價為基準轉將價差點數轉換成bps，試問哪檔類股的近月期貨在過去正逆價差的幅度大於30bps的比例最多?其日均成交口數為?  (考驗實務期貨資料判讀、近遠月期現貨時間序處理、基本統計)
def Spread(index_name, future_name):
    all_contract_minute_price = future_index_minute_price[list(filter(lambda contract:future_name in contract, future_index_minute_price.columns))]
    nearby_contract_minute_price = all_contract_minute_price.T.bfill().T.iloc[:,0]
    spread_bps = 10000*((nearby_contract_minute_price / future_index_minute_price[index_name])-1)   
    return spread_bps

def Daily_Volume(future_name):
    all_contract_minute_volume = future_minute_volume[list(filter(lambda contract:future_name in contract, future_minute_volume.columns))]
    nearby_contract_minute_volume = all_contract_minute_volume.T.bfill().T.iloc[:,0]
    nearby_contract_daily_volume = nearby_contract_minute_volume.groupby('TxDate').sum()   
    return nearby_contract_daily_volume

future_minute_price = data[data['Seccode'].str[0:2]=='FI'][['TxDate','Seccode','ETime','Px_C']].pivot(index=['TxDate','ETime'], columns='Seccode', values='Px_C')
future_minute_volume = data[data['Seccode'].str[0:2]=='FI'][['TxDate','Seccode','ETime','Trade_Vol']].pivot(index=['TxDate','ETime'], columns='Seccode', values='Trade_Vol')
future_index_minute_price = pd.merge(index_minute_price, future_minute_price, on=['TxDate','ETime'], how='left')

print("Answer3:")
print("台指期正價差大於30bps占比{:.2f}%, 日均成交口數{:.0f}口".format(100*(abs(Spread('IX0001','FITX'))>30).value_counts(normalize=True).get(True, 0), Daily_Volume('FITX').mean()))   # 台指
print("電子期正價差大於30bps占比{:.2f}%, 日均成交口數{:.0f}口".format(100*(abs(Spread('IX0027','FITE'))>30).value_counts(normalize=True).get(True, 0), Daily_Volume('FITE').mean()))   # 電子指
print("航運期正價差大於30bps占比{:.2f}%, 日均成交口數{:.0f}口".format(100*(abs(Spread('IX0037','FISH'))>30).value_counts(normalize=True).get(True, 0), Daily_Volume('FISH').mean()))   # 航運指
print("金融期正價差大於30bps占比{:.2f}%, 日均成交口數{:.0f}口".format(100*(abs(Spread('IX0039','FITF'))>30).value_counts(normalize=True).get(True, 0), Daily_Volume('FITF').mean()))   # 金融指



