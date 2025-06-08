import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import ts_delay, subtract, add, divide, multiply, rank, adv, ts_std_dev
import numpy as np

def factor_0356(data, **kwargs):
    """
    数学表达式: rank((ts_delay(close, 10) - (close + open) / 2) * (high - low) / (adv(amount, 5) + .001) / ts_std_dev(returns, 20))
    中文描述: 该因子旨在捕捉价格波动、市场活跃度与长期收益波动之间的复杂关系，以识别具有潜在反转或趋势延续特征的股票。其核心思想是结合短期价格中枢对开盘价和收盘价的偏离、日内波动幅度、短期成交活跃度以及长期收益波动性。具体而言，它计算过去10天收盘价与当日开盘价和收盘价平均值之差（衡量近期趋势与当日中枢的偏离），乘以日内高低点之差（衡量日内波动），再除以过去5天平均成交额（抑制市值大而波动小的股票，放大波动剧烈且成交活跃的股票，同时避免除以零添加0.001），最后除以过去20天收益率的标准差（标准化波动性，避免极端波动值的影响），并对最终结果进行全市场排序。排序结果越极端（无论是高排名还是低排名），可能预示着股票在特定维度下的异常表现。
    应用场景：
    1. 识别短期内具有杠杆效应的价格波动：因子值高可能意味着近期价格偏离中枢，日内波动大，且换手率活跃，同时长期波动相对稳定，可能预示着短期趋势的强化或反转。
    2. 寻找市场异动股票：当因子值短期内出现异常变化时，可能表示公司基本面或市场情绪发生了显著变化。
    3. 针对不同市场环境进行参数调整：例如，在震荡市场中，可以尝试调整`ts_delay`和`adv`的回溯周期以适应市场特性。
    """
    # 参考 factor_0050: ts_delay 的应用
    # 参考 factor_0100: (high - low) 的日内波动，以及除以小数值避免除零
    # 参考 factor_0024: adv 的应用，rank 的应用
    # 参考 factor_0055: ts_sum 的应用（这里改为 ts_std_dev 来衡量长期波动性）

    # 1. 计算 (close + open) / 2 as price_midpoint
    price_midpoint = divide(add(data['close'], data['open']), 2)

    # 2. 计算 ts_delay(close, 10) - price_midpoint (短期趋势与当日中枢的偏离)
    delay_close_10 = ts_delay(data['close'], 10)
    trend_deviation = subtract(delay_close_10, price_midpoint)

    # 3. 计算 (high - low) (日内波动幅度)
    daily_range = subtract(data['high'], data['low'])

    # 4. 计算 adv(amount, 5) (过去5天平均成交额)
    avg_amount_5 = adv(data['amount'], d=5)
    # 避免除以零
    avg_amount_5_plus_epsilon = add(avg_amount_5, 0.001)

    # 5. 计算 ts_std_dev(returns, 20) (过去20天收益率标准差)
    returns_std_dev_20 = ts_std_dev(data['returns'], d=20)
    # 避免除以零
    returns_std_dev_20 = returns_std_dev_20.replace(0, np.nan) # Replace 0 with NaN for division handling

    # 6. 计算 (trend_deviation * daily_range) / avg_amount_5_plus_epsilon
    intermediate_product = multiply(trend_deviation, daily_range)
    intermediate_ratio = divide(intermediate_product, avg_amount_5_plus_epsilon)

    # 7. 计算 final_value = intermediate_ratio / returns_std_dev_20
    # 使用numpy的where处理可能存在的除以NaN的情况，或者直接让pandas处理（会产生NaN，后续rank会忽略NaN）
    factor_value = divide(intermediate_ratio, returns_std_dev_20)

    # 8. 对最终结果进行全市场排序
    factor = rank(factor_value, rate=2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()