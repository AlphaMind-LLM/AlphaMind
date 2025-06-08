import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import ts_scale, divide, subtract, ts_rank, multiply, ts_delta, adv

def factor_0202(data, **kwargs):
    """
    数学表达式: (ts_scale(divide(subtract(high, close), subtract(high, low)), 5) * ts_rank(divide(vol, adv20), 10) * ts_rank(multiply(-1, ts_delta(close, 3)), 5))
    中文描述: 该因子旨在捕捉在成交量异常放大背景下，股票日内价格表现出的压力，以及短期价格的弱势趋势。因子由三部分相乘得到：第一部分是日内压力指标，通过计算(最高价-收盘价)/(最高价-最低价)的比值并在过去5天内进行标准化，该值越高表示收盘价越接近日内最低点，即日内卖压越大；第二部分是成交量异常放大指标，通过计算当前成交量与过去20天平均成交量的比值，并在过去10天内进行排名，排名越高表示成交量相对异常放大；第三部分是短期价格弱势指标，通过计算过去3天收盘价变化量的负值，并在过去5天内进行排名，排名越高表示短期价格下跌或弱势越显著。将这三部分相乘，旨在寻找多重负向信号的共振，高因子值可能预示着短期内存在显著的抛售压力或潜在的反转机会，适合用于识别短期交易机会。
    因子应用场景：
    1. 捕捉短期反转机会：因子值较高时，可能预示价格已遭遇显著卖压，若叠加关键支撑，可能吸引短线资金介入，形成反弹，或在下跌趋势中预示加速下跌。
    2. 风险预警：对于持有多头仓位的股票，因子值持续升高可能表明潜在的抛售压力在积聚，提示风险。
    3. 结合市场情绪：在市场情绪悲观时，高因子值可能预示超卖反弹；在市场情绪乐观时，高因子值则可能预示着资金出货。
    """

    # 1. 计算日内压力指标: (high - close) / (high - low)
    # 避免除以零，先计算分母
    data_high_minus_low = subtract(data['high'], data['low'])
    # 当high == low时，分母为0，此时设置为1避免除0错误，其比值则为0或1，ts_scale会处理异常值
    data_high_minus_low_safe = data_high_minus_low.replace(0, 1e-6) # 替换0为小正数，避免除零
    data_intra_day_pressure_ratio = divide(subtract(data['high'], data['close']), data_high_minus_low_safe)
    # 对日内压力比值在过去5天进行标准化
    data_ts_scaled_pressure = ts_scale(data_intra_day_pressure_ratio, 5)

    # 2. 计算成交量异常放大指标: ts_rank(volume / adv20, 10)
    data_adv20 = adv(data['vol'], d=20)
    # 避免除以零，与上面类似处理
    data_adv20_safe = data_adv20.replace(0, 1e-6)
    data_volume_adv_ratio = divide(data['vol'], data_adv20_safe)
    data_ts_rank_volume_amplification = ts_rank(data_volume_adv_ratio, 10)

    # 3. 计算短期价格弱势指标: ts_rank(-1 * ts_delta(close, 3), 5)
    data_ts_delta_close_3 = ts_delta(data['close'], d=3)
    data_negative_ts_delta = multiply(-1, data_ts_delta_close_3)
    data_ts_rank_price_weakness = ts_rank(data_negative_ts_delta, 5)

    # 4. 计算最终因子值：三部分相乘
    factor = multiply(data_ts_scaled_pressure, data_ts_rank_volume_amplification, data_ts_rank_price_weakness)
   
    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
