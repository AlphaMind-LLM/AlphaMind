import inspect
import numpy as np
from operators import ts_sum, ts_corr, ts_delta, ts_decay_linear, ts_rank

def factor_0221(data, **kwargs):
    """
    数学表达式: ts_corr(ts_delta(high, 1), ts_decay_linear(ts_rank(volume, 5), 10), 10) * (ts_sum(high, 20) / 20 < high ? 1 : 0)
    中文描述: DynamicBreakoutVolumeMomentum（动态突破量能因子）旨在捕捉价格突破近期高点均值时，其最高价变化与成交量排名的动态关联。该因子结合了价格突破（参考 factor_0022）的条件判断，并在此基础上，通过最高价变化与经过线性衰减处理的成交量排名相关性来进一步量化和评估市场对突破的响应。其创新性在于：1. 使用最高价而非收盘价的变化，更直接反映了突破过程中的瞬时价格强度。2. 对成交量排名进行线性衰减，使得近期成交量的排序对相关性计算的影响更大，增强了因子的时效性。3. 将价格突破作为『激活条件』，使得因子在没有突破时不产生信号，有效减少了噪声。
    因子应用场景：
    1. 捕捉强劲的上涨突破：当因子值为正，且价格突破成立时，可作为买入信号。
    2. 判断突破有效性：因子值的大小和正负可以辅助判断价格突破的质量。
    3. 趋势跟踪策略：结合因子信号，进行趋势跟踪操作。
    """

    # 1. 价格突破条件：(ts_sum(high, 20) / 20 < high)
    avg_high_20 = ts_sum(data['high'], 20) / 20
    breakout_condition = avg_high_20 < data['high']
    
    # 2. 最高价的日变化: ts_delta(high, 1)
    delta_high_1 = ts_delta(data['high'], 1)

    # 3. 成交量过去5天的排序: ts_rank(volume, 5)
    ranked_volume = ts_rank(data['vol'], 5)

    # 4. 成交量排序的线性衰减: ts_decay_linear(ts_rank(volume, 5), 10)
    decayed_ranked_volume = ts_decay_linear(ranked_volume, 10)

    # 5. 最高价日变化与线性衰减成交量排名的相关性: ts_corr(ts_delta(high, 1), ts_decay_linear(ts_rank(volume, 5), 10), 10)
    corr_delta_high_decayed_volume = ts_corr(delta_high_1, decayed_ranked_volume, 10)

    # 6. 最终因子 = 相关性 * 突破条件（转换为0或1）
    factor = corr_delta_high_decayed_volume * breakout_condition.astype(float)
    factor = factor.where(breakout_condition, 0)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()