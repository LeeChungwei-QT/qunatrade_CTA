import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, ttest_1samp
from CMoney5 import CMoney
import warnings

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', 20)
plt.style.use('ggplot')

def date_process(df: pd.DataFrame, ptype: str, return_shift: str)->pd.DataFrame:
    '''
    調整因子資料中的時間欄位。

    指定的時間頻率類型（季、月、週、日）, 調整資料集中的時間欄位資料, 將因子資料時間往後平移與股價資料對齊。

    日頻率資料日期往後移 return_shift天, 周頻率日期往後移一周, 月頻率年月往後移一個月, 季頻率年季往後移一個季

    Args:
        df (pandas.DataFrame): 包含因子資料的 DataFrame, 應包括至少兩列時間相關的欄位（例如'年季'、'年月'、'日期'等）和 '股票代號' 或 '股票名稱'。
        ptype (str): 指定資料集中因子資料的時間頻率。可接受的值為：
            - 'Q': 季頻率
            - 'M': 月頻率
            - 'W': 週頻率
            - 'D': 日頻率
        return_shift (int): 適用於日頻率因子。調整日頻率因子往未來平移幾天配對股價, default=1。

    Returns:
        pandas.DataFrame: 調整後的 DataFrame, 已根據指定時間頻率進行時間欄位的調整和排序。
    說明:
        - 如果 ptype 為 'Q'（季頻率）, 函數將移除 '年季' 欄位, 新增 '年季_adj' 為平移到下一季。
        - 如果 ptype 為 'M'（月頻率）, 函數將移除 '年月' 欄位, 新增 '年月_adj' 為平移到下一月。
        - 如果 ptype 為 'W'（週頻率）, 函數將移除 '日期' 欄位, 新增 '日期_week_adj' 為平移到下一周的日期。
        - 如果 ptype 為 'D'（日頻率）, 函數將移除 '日期' 欄位, 新增 '日期_adj' 為平移到下一日期, 由return_shift控制平移步數。
    '''
    df = df.sort_values(by=list(df.columns[:2])).reset_index(drop=True)
    if ptype=='Q':
        df['年季'] = df['年季'].astype('int32')
        df['年季_adj'] = df['年季'] + 1
        df['年季_adj'][df['年季_adj'] % 10 == 5] =df['年季_adj'][df['年季_adj'] % 10 == 5] + 96
        df = df.drop(['年季'], axis=1).sort_values(by=['年季_adj','股票代號']).reset_index(drop=True)
    elif ptype=='M':
        df['年月'] = df['年月'].astype('int32')
        df['年月_adj'] = df['年月'] + 1
        df['年月_adj'][df['年月_adj'] % 100 == 13] = df['年月_adj'][df['年月_adj'] % 100 == 13] + 88
        df = df.drop(['年月'], axis=1).sort_values(by=['年月_adj','股票代號']).reset_index(drop=True)
    elif ptype=='W':
        df['日期'] = df['日期'].astype('int32')
        df['日期_week'] = df['日期']
        df['日期_week_adj'] = df.groupby('股票名稱')['日期_week'].shift(-1).values
        df = df.sort_values(by=['日期_week','股票代號']).reset_index(drop=True)
    elif ptype=='D':
        df['日期'] = df['日期'].astype('int32')
        df['日期_adj'] = df.groupby('股票名稱')['日期'].shift(-return_shift).values
        df = df.drop(['日期'], axis=1).sort_values(by=['日期_adj','股票代號']).reset_index(drop=True)
    return df

def stock_price_process(df: pd.DataFrame)->pd.DataFrame:
    """
    處理股票價格資料, 新增不同時間頻率的欄位。

    此函數接收包含股票日期、代號、名稱、報酬率等欄位的資料，並新增調整後的年度、月份、季度等時間頻率的欄位。

    Args:
        df (pandas.DataFrame): 包含所有股票日期、代號、名稱、報酬率等欄位的資料集。

    Returns:
        pandas.DataFrame: 經過處理後的 DataFrame, 新增了調整後的年度、月份、季度等欄位，並對日期和股票代號進行排序。

    說明:
        - 依據日期欄位計算並新增 '年度'、'年月'、'年季'、'年月_adj'、'年季_adj'、'日期_adj' 等欄位。
        - 將 '漲幅(%)' 欄位轉換為 `float32` 型態，以便進行數值操作。
        - 確保 '股票代號' 為字串型態，以保持一致性。
        - 將資料依據 '日期' 和 '股票代號' 進行排序並重置索引。
    """
    df['日期'] = df['日期'].astype('int32')
    df['年度'] = df['日期'] // 10000
    df['年月'] = df['日期'] // 100
    df['年季'] = (df['年月'] // 100 * 100 + np.ceil(df['年月'] % 100 / 3)).astype('int32')
    df['年季_adj'] = df['年季']
    df['年月_adj'] = df['年月']
    df['日期_adj'] = df['日期']
    df['漲幅(%)'] = pd.to_numeric(df['漲幅(%)']).astype('float32')
    df['股票代號'] = df['股票代號'].astype(str)
    df = df.sort_values(by=['日期','股票代號']).reset_index(drop=True)
    return df

def cummulate_kdays(df: pd.DataFrame, factor: str, k: int)->pd.DataFrame:
    '''
    用於日頻率, 計算累計k日的因子資料, 並返還累計因子數值的資料集

    此函數接收包含日期、代號、名稱、因子等欄位的資料、因子名稱、累計項, 計算因子的累計k日數值作為當日因子。

    Args:
        df (pandas.DataFrame): 包含所有股票日期、代號、名稱、因子等欄位的資料集。
        factor (str): 因子名稱。
        k (int): 計算累計k日的因子。

    Returns:
        pandas.DataFrame: 經過計算後累計k日因子的 DataFrame。
    '''
    df = df.sort_values(by=list(df.columns[:2])).reset_index(drop=True)
    df[factor] = pd.to_numeric(df[factor])
    tmp = df.groupby('股票代號')[factor]
    for i in range(1, k):
        df[factor] += tmp.shift(i)
    df = df.dropna().reset_index(drop=True)
    return df

def calculate_zero(df: pd.DataFrame, factor: str, k: int =None)->None:
    '''
    用於日頻率, 計算日頻率因子資料中, 每天所有股票的因子數值為0的平均比例和標準差, 並列印結果。

    此函數接收包含日期、代號、名稱、因子等欄位的資料、因子名稱、累計項, 計算每日因子為0的平均比例和標準差, 可透過k設定累計幾日的因子數值。

    Args:
        df (pandas.DataFrame): 包含所有股票日期、代號、名稱、因子等欄位的資料集。
        factor (str): 因子名稱。
        k (int): 計算累計k日的因子, default=None。

    Returns:
        None
    '''
    df[factor] = pd.to_numeric(df[factor])
    time_col = df.columns[0]
    if k!=None:
        df = cummulate_kdays(df, factor, k)
        print(f'{factor} 累計{k}日')
    zero = df.groupby(time_col).apply(lambda x: len(x[x[factor]==0])/len(x))
    print(f'每個{time_col} {factor} 為0的平均比例:{(zero.mean()*100):.2f} %')
    print(f'每個{time_col} {factor} 為0的比例標準差:{(zero.std()*100):.2f} %')
    print()

def IC(df: pd.DataFrame, factor: str, ptype: str, holding: int, ranking)-> pd.DataFrame:
    '''
    計算因子的IC、rank IC, 返還儲存每個時間點的IC、rank IC資料集。
    
    Args:
        df (pandas.DataFrame): 包含日期、代號、名稱、報酬率、因子、rank等數值的資料集。
        factor (str): 因子名稱。
        ptype (str): 指定資料集中因子資料的時間頻率。可接受的值為：
            - 'Q': 季頻率
            - 'M': 月頻率
            - 'W': 週頻率
            - 'D': 日頻率
        holding (int): 用於日頻率
        ranking (int): 分組組數。

    Returns:
        pandas.DataFrame: 包含該因子在每個時間點上的IC、rank IC的資料集。
    '''
    result = pd.DataFrame(columns=['IC', 'rank IC'])
    if ptype=='D':
        time_col = '日期_adj'
        group = df.groupby('股票名稱')['漲幅(%)']
        for h in range(1, holding):
            df['漲幅(%)'] += group.shift(-h)
        df = df.dropna().reset_index(drop=True)
        df['漲幅(%)_rank'] = df.groupby(time_col).apply(lambda x: pd.qcut(x['漲幅(%)'], ranking, labels=False, duplicates='drop')+1).values
        ic = df.groupby(time_col).apply(lambda x: np.corrcoef(x['漲幅(%)'], x[factor])[0,1])
        rank_ic = df.groupby(time_col).apply(lambda x: spearmanr(x['漲幅(%)_rank'], x['rank'])[0])
        result['IC'] = ic
        result['rank IC'] = rank_ic
    elif (ptype=='W') or (ptype=='M') or (ptype=='Q'):
        time_col = '日期_week_adj' if ptype=='W' else ('年月_adj' if ptype=='M' else '年季_adj')
        tmp_factor = df.groupby([time_col,'股票代號'])[factor].mean().reset_index()
        tmp_rank = df.groupby([time_col,'股票代號'])['rank'].mean().reset_index()
        tmp_ret = df.groupby([time_col,'股票代號'])['漲幅(%)'].sum().reset_index()
        tmp = pd.merge(tmp_factor, tmp_ret, on=[time_col,'股票代號']).merge(tmp_rank, on=[time_col,'股票代號'])
        tmp['漲幅(%)_rank'] = tmp_ret.groupby(time_col).apply(lambda x: pd.qcut(x['漲幅(%)'], ranking, labels=False, duplicates='drop')+1).values
        ic = tmp.groupby(time_col).apply(lambda x: np.corrcoef(x['漲幅(%)'], x[factor])[0,1])
        rank_ic = tmp.groupby(time_col).apply(lambda x: spearmanr(x['漲幅(%)_rank'], x['rank'])[0])
        result['IC'] = ic
        result['rank IC'] = rank_ic
    return result.dropna()

def Performance(df, ptype, holding, ranking):
    '''
    計算因子各個分組的投組累計報酬率。

    根據不同時間頻率、持有時間長度計算該因子的分組投組累計報酬率。
    
    Args:
        df (pandas.DataFrame): 包含日期、代號、名稱、報酬率、因子、rank的資料集
        ptype (str): 指定資料集中因子資料的時間頻率。可接受的值為：
            - 'Q': 季頻率
            - 'M': 月頻率
            - 'W': 週頻率
            - 'D': 日頻率
        holding (int): 投組持有時間。
        ranking (int): 分組組數。
    
    Returns:
        pandas.DataFrame: 包含各分組投組績效的資料集。
    '''
    column = ['總報酬率','月均勝率','月均報酬','月標準差年化','月夏普年化','最大年Mdd','年風報比','顯著性(t值)']
    result = pd.DataFrame(columns=column, index=np.arange(1,11))
    fig, axes = plt.subplots(figsize=(12, 6))
    plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei']
    plt.rcParams['axes.unicode_minus'] = False
    color = ['brown','r','peru','gold','lawngreen','green','c','royalblue','darkorchid','palevioletred']
    if ptype=='D':
        column = ['年度','年月','日期']+[i for i in range(1,11)]
        portfolio_ret = pd.DataFrame(columns=column)
        tmp_rank = df.pivot_table(index=['年度','年月_adj','日期_adj'], columns=['rank','股票代號'], values='漲幅(%)')
        for t in range(len(tmp_rank)):
            row_data = list(map(str, tmp_rank.index[t]))
            tmp_today = tmp_rank.iloc[t].dropna().rename('return').reset_index()
            if holding>1:
                if (t+1)<holding:
                    tmp_windows = tmp_rank.iloc[:t+1]
                else:
                    tmp_windows = tmp_rank.iloc[t-2:t+1]
            else:
                tmp_windows = tmp_rank.iloc[t]
            for rank in range(1, ranking+1):
                stock_today = set(tmp_windows[rank].mean().dropna().index.to_list()) if holding>1 else tmp_windows[rank].dropna().index.to_list()
                ret = tmp_today[tmp_today['股票代號'].isin(stock_today)]['return'].mean()
                row_data.append(ret)
            portfolio_ret.loc[len(portfolio_ret)] = row_data
        portfolio_ret = portfolio_ret.set_index(column[:3])
        for rank in range(1, ranking+1):
            tmp_ret = portfolio_ret[rank]
            plot_ret = pd.Series(tmp_ret.values, index=tmp_ret.index.get_level_values('日期'))
            plot_ret.index = pd.to_datetime(plot_ret.index.astype(str))
            plot_ret.cumsum().plot(ax=axes, label=f'rank {rank}',color=color[rank-1])
            tmp_ret_y = tmp_ret.groupby(level=0).sum()
            tmp_ret_m = tmp_ret.groupby(level=1).sum()
            tmp_ret_d = tmp_ret.groupby(level=2).sum()
            total_return = np.round(tmp_ret_d.sum(), 2) # 總報酬率
            win_rate = np.round((tmp_ret_m>0).mean(), 2) # 月均勝率 
            average_return = np.round(tmp_ret_m.mean(), 2) # 月均報酬
            Std = np.round(tmp_ret_m.std()*np.sqrt(12), 2) # 年化標準差
            sharpe = np.round((tmp_ret_m.mean()*12)/Std, 2) # 年化夏普
            max_mdd = np.round(tmp_ret.groupby(level=0).apply(lambda x: x.cumsum().cummax()-x.cumsum()).max(), 2) # 最大年MDD
            winloss = np.round((tmp_ret_y.mean())/max_mdd, 2) # 年平均風報比
            tvalue = np.round(ttest_1samp(pd.Series(tmp_ret_m.values).astype(float), 0, nan_policy='omit')[0], 2)
            result.loc[rank] = [total_return, win_rate, average_return, Std, sharpe, max_mdd, winloss, tvalue] 

    elif (ptype=='W') or (ptype=='M') or (ptype=='Q'):
        for rank in range(1, ranking+1):
            tmp = df[df['rank']==rank].pivot_table(index=['年度','年月_adj','日期_adj'], columns='股票代號', values='漲幅(%)').mean(axis=1)
            tmp_ret_y = tmp.groupby(level=0).sum()
            tmp_ret_m = tmp.groupby(level=1).sum()
            tmp_ret_d = tmp.groupby(level=2).sum()
            tmp_ret = pd.Series(tmp_ret_d.values, index=tmp_ret_d.index.get_level_values('日期_adj'))
            tmp_ret.index = pd.to_datetime(tmp_ret.index.astype(str))
            tmp_ret.cumsum().plot(ax=axes, label=f'rank {rank}', color=color[rank-1])
            # 績效指標
            total_return = np.round(tmp_ret_d.sum(), 2) # 總報酬率
            win_rate = np.round((tmp_ret_m>0).mean(), 2) # 月均勝率 
            average_return = np.round(tmp_ret_m.mean(), 2) # 月均報酬
            Std = np.round(tmp_ret_m.std()*np.sqrt(12), 2) # 年化標準差
            sharpe = np.round((tmp_ret_m.mean()*12)/Std, 2) # 年化夏普
            max_mdd = np.round(tmp.groupby(level=0).apply(lambda x: x.cumsum().cummax()-x.cumsum()).max(), 2) # 最大年MDD
            winloss = np.round((tmp_ret_y.mean())/max_mdd, 2) # 年平均風報比
            tvalue = np.round(ttest_1samp(pd.Series(tmp_ret_m.values).astype(float), 0, nan_policy='omit')[0], 2)
            result.loc[rank] = [total_return, win_rate, average_return, Std, sharpe, max_mdd, winloss, tvalue]
    return result



def market_factor_testing(data_market: pd.DataFrame, data_factor: pd.DataFrame, factor: str, ptype: str = 'D', lags: int = 1, holding: int = 1, return_shift: int = 1) -> pd.DataFrame:
    '''
    整體市場因子對大盤指數的因子回測函數。

    將回測區間內的每個時間點視作同期的樣本進行因子回測(IC、rank IC)。

    Args:
        data_market (pandas.DataFrame): 包含大盤數據的資料，資料欄位包括"日期"、"股票代號"、"股票名稱"、"漲幅(%)"。
        data_factor (pandas.DataFrame): 包含因子數據的資料，資料欄位包括"日期"、"股票代號"、"股票名稱"、"因子"。
                                        時間欄位是因子頻率不同: "日期"(日頻率、周頻率)、"年月"(月頻率)、"年季"(季頻率)。
        factor (str): 因子名稱。
        ptype (str): 因子時間頻率, default='D'。
        lags (int): 用於日頻率, 累計過去幾日的因子, default=1。
        holding (int): 對未來幾日報酬率進行回測, default=1。
        return_shift (int): 適用於日頻率因子。調整日頻率因子往未來平移幾天配對股價, default=1。
    
    Returns:
        pandas.DataFrame: 回測後的完整數據集, 包含時間、股票、報酬率、因子、因子rank。
    '''
    data_market = stock_price_process(data_market)
    data_factor['日期_adj'] = data_factor['日期'].astype('int32').shift(-return_shift)
    data_factor[factor] = pd.to_numeric(data_factor[factor])
    data_factor = data_factor.sort_values(data_factor.columns[0]).dropna().reset_index(drop=True)
    # factor累計K日
    if lags!=1:
        tmp = data_factor[factor]
        for lag in range(1, lags):
            data_factor[factor] += tmp.shift(lag)
        data_factor = data_factor.dropna()
    # 大盤報酬率計算K日
    if holding!=1:
        tmp = data_market['漲幅(%)']
        for h in range(1, holding):
            data_market['漲幅(%)'] = (data_market['漲幅(%)']/100+1)*(tmp.shift(-h)*100+1)*100-1
    # factor ranking
    data_factor[factor+'_rank'] = data_factor[factor].rank(ascending=True)
    data_factor['rank'] = pd.qcut(data_factor[factor+'_rank'], 10, labels=False, duplicates='drop')+1 
    data_market['漲幅(%)_rank'] = pd.qcut(data_market['漲幅(%)'].rank(ascending=True), 10, labels=False, duplicates='drop')+1
    data_merge = pd.merge(data_market, data_factor, on=['日期_adj']).dropna()
  
    # IC
    IC = np.corrcoef(data_merge['漲幅(%)'], data_merge[factor])[0,1]
    rank_ic = spearmanr(data_merge['漲幅(%)_rank'], data_merge['rank'])[0]
    print(f'======= {factor}:{ptype}頻率因子累計{lags}天，大盤報酬率持有{holding}天 =======')
    print(f'------{factor}:有效性檢定------')
    print(f'IC       : {IC:.3f}')
    print(f'rank IC  : {rank_ic:.3f}') 

    return data_merge

def testing(data_price: pd.DataFrame, data_factor: pd.DataFrame, factor: str, ptype: str, lags: int = 1 , holding: int = None, ranking: int = 10, drop_zero: bool = False, return_shift: int = 1):
    '''
    因子分組對股票報酬率進行回測。

    函數接收股價資料、因子資料, 將因子依照大小進行分組後計算IC、rank IC, 再計算各個分組的報酬率和績效統計, 最後依序印出分組邊界、IC、績效統計表、報酬率曲線圖, 可將績效統計表匯出成.csv、報酬率曲線圖匯出成.png(已註解掉)。

    Args:
        data_price (pandas.DataFrame): 包含股票數據的資料，資料欄位包括"日期"、"股票代號"、"股票名稱"、"漲幅(%)"。
        data_factor (pandas.DataFrame): 包含因子數據的資料，資料欄位包括"日期"、"股票代號"、"股票名稱"、"因子"。
                                        時間欄位是因子頻率不同: "日期"(日頻率、周頻率)、"年月"(月頻率)、"年季"(季頻率)。
        factor (str): 因子名稱, 與data_factor的因子欄位相同。
        ptype (str): 因子時間頻率。日頻率:"D", 周頻率:"W", 月頻率:"M", 季頻率:"Q"。
        lags (int): 適用於日頻率因子。控制因子要使用累計過去幾日的數值, 非日頻率因子不需設定, default=1。
        holding (int): 適用於日頻率因子。控制因子對對未來幾日報酬率進行回測, 非日頻率因子不需設定, default=1。
        ranking (int): 控制將因子ranking成幾組, default=10。
        drop_zero (bool): 控制是否將因子數值等於0的資料排除, default=False。
        return_shift (int): 適用於日頻率因子。調整日頻率因子往未來平移幾天配對股價, default=1。
    
    Returns:
        pandas.DataFrame: 回測後的完整數據集, 包含時間、股票、報酬率、因子、因子rank。(已註解掉)
    '''
    # data pre-process
    data_price = data_price.drop(data_price[data_price['股票名稱'].str[-2:]=='DR'].index).reset_index(drop=True)
    data_factor = data_factor.drop(data_factor[data_factor['股票名稱'].str[-2:]=='DR'].index).reset_index(drop=True)
    data_factor[factor] = pd.to_numeric(data_factor[factor]).astype('float32')
    data_factor['股票代號'] = data_factor['股票代號'].astype(str)
    # date process
    data_price = stock_price_process(data_price)
    data_factor = date_process(data_factor, ptype, return_shift)
    if ptype == 'Q':
        time_col = '年季_adj'
        holding = 60 if holding == None else holding
    elif ptype == 'M':
        time_col = '年月_adj'
        holding = 20 if holding == None else holding
    elif ptype == 'W':
        time_col = '日期_week_adj'
        holding = 5 if holding == None else holding
        data_price = data_price[data_price['日期']>data_factor['日期'].min()]
        data_price = pd.merge(data_price, data_factor[['日期','股票代號','日期_week']], on=['日期','股票代號'], how='left')
        data_price['日期_week_adj'] = data_price['日期_week'].bfill()
        data_factor = data_factor.drop(['日期','日期_week'], axis=1)
    elif ptype == 'D':
        time_col = '日期_adj'
        holding = 1 if holding == None else holding

    # 累計K日因子
    if ptype=='D':
        group = data_factor.groupby('股票名稱')[factor]
        for lag in range(1, lags):
            data_factor[factor] += group.shift(lag)
    data_factor = data_factor.dropna().reset_index(drop=True)

    # 移除因子等於0
    if drop_zero == True:
        data_factor = data_factor[data_factor[factor]!=0]

    # factor ranking
    data_factor[factor+'_rank'] = data_factor.groupby(time_col)[factor].rank(ascending=True).astype('float32')
    group = data_factor.set_index(['股票名稱'])
    group = group.groupby(time_col).apply(lambda x: pd.qcut(x[factor+'_rank'], ranking, labels=False, duplicates='drop')+1)
    group = group.rename('rank').reset_index()
    data_factor = pd.merge(data_factor, group, on=[time_col,'股票名稱'], how='left').dropna()
    data_factor['rank'] = data_factor['rank'].astype('int16')
    data_merge = pd.merge(data_price, data_factor, on=[time_col,'股票代號','股票名稱'])
    
    # ranking gap
    group = data_factor.groupby(['rank',time_col])[factor]
    rank_gap = group.apply(lambda x: x.max()).rename('upper_bond').reset_index()
    rank_gap['lower_bond'] = group.apply(lambda x: x.min()).values
    print(f'======= {factor} 分組邊界 =======')
    for rank in range(1, ranking+1):
        tmp = rank_gap[rank_gap['rank']==rank]
        print(f"rank {rank} 的平均上下界:( {tmp['lower_bond'].mean():.2f} ~ {tmp['upper_bond'].mean():.2f} )")

    # IC 
    result = IC(data_merge.copy(), factor, ptype, holding, ranking)
    t_ic, pvalue_ic = ttest_1samp(result['IC'], 0)
    t_rkic, pvalue_rkic = ttest_1samp(result['rank IC'], 0)
    IR_ic = abs(result['IC'].mean() / result['IC'].std())
    IR_rkic = abs(result['rank IC'].mean() / result['rank IC'].std())
    if ptype=='D':
        print(f'======= {factor}:{ptype}頻率因子累計{lags}天，投組持有{holding}天 =======')
    elif ptype=='M' or ptype=='Q':
        print(f'======= {factor}:{ptype}頻率因子，投組持有{holding}天 =======')
    print(f'------有效性檢定------')
    print(f'IC       : {result.mean()[0]:.3f}')
    print(f'IC顯著性 : t值={t_ic:.3f}, p值={pvalue_ic:.3f}')
    print(f'IR      : {IR_ic:.3f}')
    print('------------------------------------')
    print(f'rank IC       : {result.mean()[1]:.3f}')
    print(f'rank IC顯著性 : t值={t_rkic:.3f}, p值={pvalue_rkic:.3f}')
    print(f'rank IR      : {IR_rkic:.3f}')  
    print('------------------------------------')   
    
    # portfolio performance
    result = Performance(data_merge.copy(), ptype, holding, ranking)
    #result.to_csv(f'.\{factor}_累計{lags}日_投組持有{holding}天.csv', index=None, encoding='Utf-8-sig') 
    print(f'------投組績效表------')
    print(result)
    if ptype=='D':
        plt.title(f'{factor}:累計{lags}日 投組持有{holding}天')
    elif ptype=='M' or ptype=='Q':
        plt.title(f'{factor}:投組持有{holding}天')
    plt.xlabel('時間')
    plt.ylabel('累積報酬率(%)')
    plt.legend()
    #plt.savefig(f'.\{factor}_累計{lags}日_投組持有{holding}天.png')
    plt.show()


if __name__=="__main__":
    begin = "20210101"
    end = "20231231"
    tbname = "日收盤還原表排行"
    column = "日期,股票代號,股票名稱,[漲幅(%)]"
    data_stock_price = CMoney().Sql_data(f"SELECT {column} FROM {tbname} WHERE 日期>={begin} AND 日期<={end} AND len(股票代號)=4 AND left(股票代號,2) != '00' AND right(股票代號,2) != 'DR'", tbname)
    import time
    time.sleep(10)
    tbname = "日常用技術指標表"
    column = "日期,股票代號,股票名稱,[RSI(5)]"
    data_rsi = CMoney().Sql_data(f"SELECT {column} FROM {tbname} WHERE 日期>={begin} AND 日期<={end} AND len(股票代號)=4 AND left(股票代號,2) != '00' AND right(股票代號,2) != 'DR'", tbname)
    factor = "RSI(5)"
    testing(data_price=data_stock_price, data_factor=data_rsi, factor=factor, ptype="D")