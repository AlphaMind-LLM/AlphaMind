import inspect
import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import ts_rank, ts_decay_linear, ts_corr, rank, ts_delta, multiply

def factor_0381(data, **kwargs):
    """
    数学表达式: (-1 * ts_rank(ts_decay_linear(ts_corr(vwap, vol, 15), 10), 7)) * rank(ts_delta(close, 5))
    中文描述: 本创新因子旨在捕捉股票量价关系的衰减趋势，并结合短期价格变化导致的横截面排序，以识别潜在的价格反转机会。首先，计算过去15天内成交量加权平均价（VWAP）与成交量（vol）之间的相关性，该相关性反映了资金流向与股价变动的配合程度。接着，对该相关性序列进行10天的线性衰减处理，赋予近期数据更高的权重，从而捕捉量价关系最新的动态。然后，对衰减后的相关性在过去7天内进行时间序列排名，并取其负值，这意味着当近期量价关系相关性持续下降时，因子值倾向于更高。同时，计算收盘价在过去5天内的变化率，并对该变化率进行全市场横截面排名。最后，将量价相关性时间序列负排名与收盘价变化率的横截面排名相乘。该因子试图识别那些近期量价配合出现弱化或反转迹象，但短期价格却有显著变动（超涨或超跌）的股票，预示着潜在的动量反转或超跌反弹机会。这在之前的因子基础上，着重强调了VWAP和Vol的内在关系，并结合了更直接的价格涨跌来衡量其短期变动，且结合了时间序列排名和横截面排名的双重考量，使得因子更加全面。

    应用场景：
    1. **潜在反转识别**：因子值较高的股票可能预示着量价关系正在发生变化，且价格短期内积累了足够的变化，是捕捉短期反转的有力工具。
    2. **配合其他因子**：可作为动量反转策略的一部分，与价值、成长等因子结合，寻找被市场低估或高估的股票。
    3. **风险管理**：当股票的量价关系持续恶化，且价格持续单边运行时，因子值可能较低，可用于识别具有潜在回调风险的股票。

    参数说明：
    - `vwap`: 股票日成交量加权平均价。
    - `vol`: 股票日成交量。
    - `close`: 股票日收盘价。
    - `ts_corr(vwap, vol, 15)`: 计算过去15天VWAP与成交量的相关性，理解资金流向与价格趋势的一致性。
    - `ts_decay_linear(..., 10)`: 对上述相关性进行10天的线性衰减处理，关注近期量价关系的变化。
    - `ts_rank(..., 7)`: 对衰减后的相关性在过去7天内进行时间序列排名，衡量其在时间维度上的相对强弱。
    - `ts_delta(close, 5)`: 计算收盘价过去5天内的变化率，捕捉短期价格涨跌幅。
    - `rank(...)`: 对收盘价变化率进行全市场横截面排序，比较个股短期价格变化的相对强度。
    """
    # 1. 计算 ts_corr(vwap, vol, 15)
    vwap_vol_corr = ts_corr(data['vwap'], data['vol'], d=15)

    # 2. 计算 ts_decay_linear(vwap_vol_corr, 10)
    decayed_corr = ts_decay_linear(vwap_vol_corr, d=10)

    # 3. 计算 ts_rank(decayed_corr, 7) 并取负值
    negative_ts_rank_decayed_corr = multiply(-1, ts_rank(decayed_corr, d=7))

    # 4. 计算 ts_delta(close, 5)
    delta_close = ts_delta(data['close'], d=5)

    # 5. 计算 rank(delta_close)
    ranked_delta_close = rank(delta_close)

    # 6. 将两部分相乘
    factor = multiply(negative_ts_rank_decayed_corr, ranked_delta_close)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data