import inspect
import numpy as np
from operators import rank, ts_corr, ts_rank, ts_min, divide, signed_power, adv

def factor_0122(data, **kwargs):
    """
    数学表达式: (ts_rank(ts_corr(rank(close), rank(vol), 5), 3) * rank(divide(vwap, ts_min(vwap, 15)))) * signed_power(ts_corr(rank(open), rank(adv30), 10), 0.5)
    中文描述: 新的创新因子 VolPriceRelativeStrength 旨在捕捉短期量价关系的趋势、价格相对于近期低点的相对强度，并结合历史量价关系的修正。这个因子融合了参考因子0025、0074和0093的思想，并在结构和逻辑上进行了创新。
    因子首先计算过去5天收盘价排名与成交量排名之间的动态相关性，并对该相关性序列在过去3天内进行时间序列排名，这部分捕捉了短期量价同步性的趋势。正相关表明量价齐升或齐跌，负相关表明量价背离。
    接着，计算当前成交量加权平均价(vwap)与过去15天vwap最小值的比值，并对其进行截面排名。使用比值而不是差值，旨在更好地衡量价格相对于近期低点的相对强度，避免绝对价格水平的影响。排名操作使其在不同市值股票间具有可比性。
    最后，将前两部分的乘积，再乘以历史（5天前）开盘价排名与30天平均成交额排名在过去10天内的相关性的带符号平方根（0.5次幂）。引入'adv30'衡量流动性，'open'作为价格序列起点，旨在引入历史盘口数据的趋势过滤。使用'signed_power'而非线性乘法，旨在对修正项施加非线性权重，同时保留其正负方向的意义。
    该因子综合了短期量价动量、价格的相对强势以及历史量价的趋势修正，旨在筛选出具有潜力的股票：因子值越高，可能表示短期量价配合良好且价格强势，同时历史量价修正项为正向增强，预示着上涨潜力；反之则可能预示着下跌风险。

    应用场景：
    1. 捕捉短期交易机会：识别那些量价配合良好，价格强势并得到历史量价关系趋势验证的股票进行短线操作。
    2. 趋势追踪与反转信号辅助：高因子值可能预示着上涨趋势的延续或反转机会，低因子值可能预示下跌。
    3. 风险管理：因子值异常低可能预示着量价背离或价格疲软，提示潜在风险。
    """

    # Component 1: 短期量价同步性趋势
    # ts_corr(rank(close), rank(vol), 5)
    rank_close = rank(data['close'])
    rank_vol = rank(data['vol'])
    corr_close_vol = ts_corr(rank_close, rank_vol, 5)
    # ts_rank(..., 3)
    tsrank_corr_close_vol = ts_rank(corr_close_vol, 3)

    # Component 2: 价格相对于近期低点的相对强度
    # rank(divide(vwap, ts_min(vwap, 15)))
    tsmin_vwap = ts_min(data['vwap'], d=15)
    # Avoid division by zero by adding a small epsilon to tsmin_vwap if it's zero or close to zero
    ratio_vwap_tsmin_vwap = divide(data['vwap'], tsmin_vwap.replace(0, np.nan).fillna(1e-6))
    rank_vwap_relative_strength = rank(ratio_vwap_tsmin_vwap)

    # Component 3: 历史量价的趋势修正
    # signed_power(ts_corr(rank(open), rank(adv30), 10), 0.5)
    rank_open = rank(data['open'])
    data['adv30'] = adv(data['vol'], 30)
    rank_adv30 = rank(data['adv30'])
    corr_open_adv30 = ts_corr(rank_open, rank_adv30, 10)
    # signed_power(..., 0.5)
    signed_power_corr_open_adv30 = signed_power(corr_open_adv30, 0.5)
    
    # Final Factor Calculation
    factor = tsrank_corr_close_vol * rank_vwap_relative_strength * signed_power_corr_open_adv30

    # Clean up auxiliary data if created within the function and not needed elsewhere
    del data['adv30']

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
