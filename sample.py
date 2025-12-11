import os
import numpy as np
import pandas as pd
import yfinance as yf
import seaborn as sns
import matplotlib.pyplot as plt
import datetime as dt

stock = 'AAPL'
start = '2010-01-01'
end = '2023-12-31'
fund = 1000
feerate = 0.003
length = 14
stdtimes = 1.5

data = yf.download(stock, start=start, end=end)
data.columns = ['open', 'high', 'low', 'close', 'adj close', 'volumn']
data['close'].plot(figsize=(8,5), grid=True, label=stock)
plt.legend()
plt.show()

##
data['ma'] = data['close'].rolling(window=length, center=False).mean()
data['std'] = data['close'].rolling(window=length, center=False).std()
data = data.dropna(axis=0)
df = np.array(data)
time_arr = np.array(data.index)
##
Position = None
buy = []
sell = []
sellshort = []
buytocover = []
timelist = []
profit_list = []
profit_fee_list = []
profit_fee_realized_list = []

for t in range(len(df)):
    
    if t == len(df)-1:
        profit_list.append(0)
        profit_fee_list.append(0)
        break

    elif t == len(df-2):
        if Position == None:
            profit_list.append(0)
            profit_fee_list.append(0)
            continue
        elif Position == 'buy':
            profit = tempsize*(df[t+1, 0] - df[t, 0])
            profit_list.append(profit)
            pl = tempsize*(df[t+1, 0] - df[temptime, 0])
            profit_fee = profit - feerate*(fund + pl)
            profit_fee_list.append(profit_fee)
            sell.append(time_arr[t+1])
            profit_fee_realized = pl - feerate*(fund + pl)
            profit_fee_realized_list.append(profit_fee_realized)
            continue
        elif Position == 'sell':
            profit = tempsize*(df[t, 0] - df[t+1, 0])
            profit_list.append(profit)
            pl = tempsize*(df[temptime, 0] - df[t+1, 0])
            profit_fee = profit - feerate*(fund + pl)
            profit_fee_list.append(profit_fee)
            sell.append(time_arr[t+1])
            profit_fee_realized = pl - feerate*(fund + pl)
            profit_fee_realized_list.append(profit_fee_realized)
            continue

    if Position == None:
        profit_list.append(0)
        profit_fee_list.append(0)

        if df[t, 3] > df[t, 6] + stdtimes*df[t, 7]:
            Position = 'buy'
            tempsize = fund / df[t+1, 0]
            temptime = t+1
            buy.append(time_arr[temptime])
            
        elif df[t, 3] < df[t, 6] - stdtimes*df[t, 7]:
            Position = 'sell'
            tempsize = fund / df[t+1, 0]
            temptime = t+1
            sellshort.append(time_arr[temptime])
            

    elif Position == 'buy':
        profit = tempsize*(df[t+1, 0] - df[t, 0])
        profit_list.append(profit)

        if df[t, 3] < df[t,6]:
            Position = None
            pl = tempsize*(df[t+1, 0] - df[temptime, 0])
            profit_fee = profit - feerate*(fund + pl)
            profit_fee_list.append(profit_fee)
            sell.append(time_arr[t+1])

            profit_fee_realized = pl - feerate*(fund + pl)
            profit_fee_realized_list.append(profit_fee_realized)
        else:
            profit_fee = profit
            profit_fee_list.append(profit_fee)
    
    elif Position == 'sell':
        profit = tempsize*(df[t, 0] - df[t+1, 0])
        profit_list.append(profit)

        if df[t, 3] > df[t, 6]:
            Position = None
            pl = tempsize*(df[temptime, 0] - df[t+1, 0])
            profit_fee = profit - feerate*(fund + pl)
            profit_fee_list.append(profit_fee)
            buytocover.append(time_arr[t+1])

            profit_fee_realized = pl - feerate*(fund + pl)
            profit_fee_realized_list.append(profit_fee_realized)
        else:
            profit_fee = profit
            profit_fee_list.append(profit_fee)

equity = pd.DataFrame({'profit':np.cumsum(profit_list), 'profitfee':np.cumsum(profit_fee_list)}, index=time_arr)    
equity.plot(grid=True, figsize=(12, 6))
plt.show()

## 
equity['equity'] = equity['profitfee'] + fund
equity['drawdown_percent'] = (equity['equity'] / equity['equity'].cummax()) - 1
equity['drawdown'] = equity['equity'] - equity['equity'].cummax()

##
fig, ax = plt.subplots(figsize = (16,6))
high_index = equity[equity['profitfee'].cummax() == equity['profitfee']].index
equity['profitfee'].plot(label = 'Total Profit', ax = ax, c = 'r', grid=True)
plt.fill_between(equity['drawdown'].index, equity['drawdown'], 0, facecolor  = 'r', label = 'Drawdown', alpha=0.5)
plt.scatter(high_index, equity['profitfee'].loc[high_index],c = '#02ff0f', label = 'High')
plt.legend()
plt.ylabel('Accumulated Profit')
plt.xlabel('Time')
plt.title('Profit & Drawdown', fontsize=16)
plt.show()
##
profit = equity['profitfee'].iloc[-1]
ret = equity['equity'][-1]/equity['equity'][0] - 1
mdd = abs(equity['drawdown_percent'].min())
calmarRatio = ret / mdd
tradeTimes = len(buy)+len(sellshort)
annualret = ret / ((pd.to_datetime(end)-pd.to_datetime(start)).days) / 365
averageret = ret / tradeTimes
winRate = len([i for i in profit_fee_realized_list if i > 0]) / len(profit_fee_realized_list)
profitFactor = sum([i for i in profit_fee_realized_list if i > 0]) / abs(sum([i for i in profit_fee_realized_list if i < 0]))
winLossRatio = np.mean([i for i in profit_fee_realized_list if i > 0]) / abs(np.mean([i for i in profit_fee_realized_list if i < 0]))

print(f'總獲利金額: ${np.round(profit,2)}')
print(f'總報酬率: {np.round(ret,4)*100}%')
print(f'最大回檔: {np.round(mdd,4)*100}%')
print(f'calmarRatio: {np.round(calmarRatio,2)}')
print(f'交易次數: {tradeTimes}')
print(f'平均年報酬率: {np.round(annualret,4)}%')
print(f'平均單筆報酬率: {np.round(averageret,4)}%')
print(f'勝率: {np.round(winRate,4)*100}%')
print(f'獲利因子: {np.round(profitFactor,2)}')
print(f'盈虧比: {np.round(winLossRatio,2)}')

