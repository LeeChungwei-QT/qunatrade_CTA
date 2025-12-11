import pandas as pd
import numpy as np


# Read Data
data = pd.read_csv("data.csv", dtype={"Seccode":object})

#print(data.head())
#print(set(data['Seccode']))

# Answer 1
etf_code = [i for i in set(data['Seccode']) if i[:2]=='00']
etf_index = [i for i in data.index if data.loc[i, 'Seccode'][:2]=='00']
data_etf = data.loc[etf_index].sort_values(by='TxDate').reset_index(drop=True)

max_code = None
max_day = None
max_vol = None
for code in etf_code:
    df = data_etf[data_etf['Seccode']==code]#單一之ETF
    date = sorted(set(df['TxDate']))
    volatility = []
    for d in date:
        temp = df[df['TxDate']==d]
        ret = temp['Px_C'].pct_change().dropna()
        volatility.append(np.std(ret))
    new_vol = np.max(volatility)
    if max_vol == None:
        max_vol = new_vol
        max_code = code
        max_day = date[volatility.index(max_vol)]
    else:
        if max_vol<new_vol:
            max_vol = new_vol
            max_code = code
            max_day = date[volatility.index(max_vol)]
print('Answer1:')
print(f'最大單日分鐘報酬波動度ETF:{max_code}')
print(f'出現日期:{max_day}')
print(f'最大波動度:{max_vol}')
print()

# Answer 2 
def BB(date, code):
    temp = data[data['Seccode']==code]
    temp = temp[temp['TxDate']==d]
    temp['ma'] = temp['Px_C'].rolling(window=20).mean()
    temp['std'] = temp['Px_C'].rolling(window=20).std()
    temp = temp.dropna()
    n1, n2 = 0, 0
    for i in range(temp.shape[0]):
        if i==0:
            continue
        if (temp.iloc[i-1]['Px_H']<temp.iloc[i-1]['ma']+2*temp.iloc[i-1]['std'])&(temp.iloc[i]['Px_H']>temp.iloc[i]['ma']+2*temp.iloc[i]['std']):
            n1 += 1 
        elif (temp.iloc[i-1]['Px_L']>temp.iloc[i-1]['ma']-2*temp.iloc[i-1]['std'])&(temp.iloc[i]['Px_L']<temp.iloc[i]['ma']-2*temp.iloc[i]['std']):
            n2 += 1
    print('Answer2:')
    print(f'指數代號{code}在{date}共上穿布林通道{n1}次且下穿布林通道{n2}次')
    print()
    return None


BB('2024-04-01','IX0001')#範例測試
# Answer 3


# 繳交檔案時請記得將檔名改為您的姓名，祝考試順利!