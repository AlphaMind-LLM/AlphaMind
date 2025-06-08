import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import divide, subtract, add, rank, ts_rank, ts_corr, ts_sum, ts_decay_linear, adv, multiply

def factor_0124(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_rank(divide(subtract(close, open), add(subtract(high, low), 0.001)), 5) * (1 + rank(ts_corr(ts_sum(returns, 250), rank(ts_decay_linear(divide(vol, adv(vol, 20)), 9)), 10)))))
    中文描述: PriceMomentumVolumeTrend因子旨在识别短期价格走势强劲，并与长期趋势和成交量活跃度形成共振的股票。该因子首先计算日的“价格能量比”（收盘价-开盘价 / (最高价-最低价+0.001)），衡量当日价格波动中主要涨跌幅的占比，并对其进行5日时间序列排名。接着，计算过去250天收益率之和与过去20天平均成交额加权线性衰减排名之间的10日相关性，反映长期趋势与成交量价关系。最后，将价格能量比的排名与长期趋势及成交量关系的排名进行乘积并取负后再次排名，使得短期价格爆发力、长期趋势和成交量有效性结合。高的因子值代表短期价格强势和长期趋势的结合在成交量活跃度下得到验证。

    应用场景:
    1. 趋势跟踪策略：寻找短期动能强劲且长期趋势健康的股票，进行买入或持有操作。
    2. 量价共振验证：因子中融入了成交量活跃度，可用于验证价格信号的可靠性，避免无量上涨或下跌。
    3. 多因子模型输入：作为综合量化选股模型中的一个组成部分，与其他类型的因子结合使用，提高预测准确性。
    """

    # 1. 计算价格能量比: (close - open) / ((high - low) + .001)
    close_minus_open = subtract(data['close'], data['open'])
    high_minus_low_plus_001 = add(subtract(data['high'], data['low']), 0.001)
    price_energy_ratio = divide(close_minus_open, high_minus_low_plus_001)

    # 2. 对价格能量比进行5日时间序列排名
    ts_rank_price_energy = ts_rank(price_energy_ratio, d=5)

    # 3. 计算过去250天收益率之和
    ts_sum_returns_250 = ts_sum(data['returns'], d=250)

    # 4. 计算过去20天平均成交额 (adv20)
    adv20_vol = adv(data['vol'], d=20)

    # 5. 计算 (volume / adv20) 的线性衰减排名
    volume_over_adv20 = divide(data['vol'], adv20_vol)
    rank_ts_decay_linear_volume_adv20 = rank(ts_decay_linear(volume_over_adv20, d=9))

    # 6. 计算ts_sum_returns_250与rank_ts_decay_linear_volume_adv20的10日相关性
    corr_long_trend_volume = ts_corr(ts_sum_returns_250, rank_ts_decay_linear_volume_adv20, d=10)

    # 7. 对相关性结果进行排名并加1
    rank_corr_long_trend_volume = add(1, rank(corr_long_trend_volume))

    # 8. 将价格能量比的排名与长期趋势及成交量关系的排名进行乘积
    intermediate_result = multiply(ts_rank_price_energy, rank_corr_long_trend_volume)

    # 9. 对最终结果进行排名并取负
    factor = multiply(-1, rank(intermediate_result))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()