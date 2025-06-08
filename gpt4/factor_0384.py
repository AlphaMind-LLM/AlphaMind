import inspect
import numpy as np
from operators import rank, ts_corr, ts_delay, ts_std_dev, ts_decay_linear, ts_delta, subtract, divide, multiply, sign

def factor_0384(data, **kwargs):
    """
    数学表达式: rank(subtract(divide(ts_corr(returns, ts_delay(vwap, 1), 10), ts_std_dev(vol, 5)), multiply(ts_decay_linear(ts_delta(close, 3), 15), sign(close - ts_delay(close, 1)))))
    中文描述: 该创新性因子旨在捕捉在成交量加权平均价波动背景下的价格动量反转信号，并结合近期价格震荡程度进行调整。前半部分通过计算未来收益率与前日vwap的10日相关性，并除以5日成交量标准差的排名，旨在衡量价格趋势的稳定性与波动性对动量延续的影响。相关性越高，说明价格趋势一致性越强，反之则可能存在反转。分母的成交量标准差则用于对市场活跃度进行标准化。后半部分通过计算收盘价3日变化的线性衰减值，并乘以日收益率的符号，旨在量化近期价格震荡幅度和方向，以识别潜在的超买超卖状态。最后将两部分相减并进行秩排序，因子值越低，可能表明股票在近期成交量波动相对平稳的情况下，价格呈现出较强的负向动量反转或正向震荡回调，可能存在买入机会。
    应用场景：
    1. 短期反转策略：因子值较低时，可能预示股票超跌反弹或超涨回调，寻找买入或卖出机会。
    2. 市场情绪评估：结合其他指标，因子值极端变化可能反映市场情绪的极端情况。
    3. 机器学习特征：作为预测股票未来收益或波动性的输入特征，结合成交量和价格行为。
    """
    # 前半部分：价格动量与波动率的结合
    # 收益率与前日vwap的10日相关性
    corr_returns_delayed_vwap = ts_corr(data['returns'], ts_delay(data['vwap'], 1), d=10)
    # 5日成交量标准差
    vol_std_dev_5 = ts_std_dev(data['vol'], d=5)
    # 相关性除以成交量标准差
    part1 = divide(corr_returns_delayed_vwap, vol_std_dev_5)

    # 后半部分：价格震荡幅度和方向
    # 收盘价3日变化的线性衰减
    close_delta_3_decay = ts_decay_linear(ts_delta(data['close'], d=3), d=15)
    # 日收益率的符号
    # 注意：ts_delay(close, 1)是昨日收盘价，close - ts_delay(close, 1)是今日涨跌幅的绝对值
    # 此处取sign(close - ts_delay(close, 1))来表示当日价格变动方向
    daily_price_change_sign = sign(subtract(data['close'], ts_delay(data['close'], 1)))
    # 线性衰减值乘以日收益率的符号
    part2 = multiply(close_delta_3_decay, daily_price_change_sign)

    # 最终因子：前半部分减去后半部分，并进行排名
    raw_factor = subtract(part1, part2)
    factor = rank(raw_factor)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
