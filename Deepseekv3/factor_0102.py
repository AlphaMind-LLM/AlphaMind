import inspect
from Deepseekv3.operators import ts_sum, divide, ts_scale, ts_corr, ts_delay, add, subtract, rank

def factor_0102(data, **kwargs):
    """
    数学表达式: rank(add(ts_scale(divide(ts_sum(close, 7), 7)), ts_scale(ts_corr(vwap, ts_delay(close, 5), 230)))) + rank(subtract(open, close))
    中文描述: 该因子旨在捕捉市场中的动量反转效率。它结合了短期均值回归的趋势、中长期量价相关性以及日内价格反转信号。具体来说，因子首先计算过去7天收盘价的平均值，并进行标准化处理，以衡量价格的短期均值回归潜力；接着，计算成交量加权平均价（VWAP）与5天前收盘价在过去230天的相关性，并进行标准化，以捕捉中长期量价关系的效率。将这两部分标准化后的结果相加，并进行全局排序。此外，再将当天的开盘价与收盘价之差（衡量日内反转动量）进行全局排序，最后将两个排序结果相加。该因子值较高的股票可能预示着短期均值即将回归，同时中长期量价关系健康，且日内存在一定的反转力量，这些股票可能具有更强的价格修正和效率回升的潜力。应用场景包括：1. **动量反转策略**：选择因子值较高的股票，预期其价格在短期内可能发生反转或效率提升。2. **择时交易**：作为辅助指标，判断市场或个股的超买超卖状态，结合其他技术指标进行买卖决策。3. **组合构建**：筛选出兼具短期回调潜力与中长期健康量价关系的资产，构建多元化投资组合。
    """

    # Factor_0031 的第一部分变体：结合了价格的短期均值偏离和中长期的量价相关性:
    # 1. 计算 ts_sum(close, 7)
    ts_sum_close = ts_sum(data['close'], 7)
    # 2. 计算 (ts_sum(close, 7) / 7)
    avg_close = divide(ts_sum_close, 7)
    # 3. 计算 ts_delay(close, 5)
    ts_delay_close = ts_delay(data['close'], 5)
    # 4. 计算 ts_corr(vwap, ts_delay(close, 5), 230)
    ts_corr_vwap_close = ts_corr(data['vwap'], ts_delay_close, 230)

    # 5. 标准化并相加：ts_scale(avg_close) 和 ts_scale(ts_corr_vwap_close)
    # 这里进行创新，将均值直接标准化，而不是和当天close相减后标准化，目的是关注均值本身的位置
    part1_component = add(ts_scale(avg_close), ts_scale(ts_corr_vwap_close))

    # Factor_0036 的第二部分：日内反转信号 (open - close)
    # 1. 计算 (open - close)
    open_minus_close = subtract(data['open'], data['close'])

    # 对两部分结果进行排序并相加
    # 将综合了均值回归和量价效率的部分进行排序
    rank_part1 = rank(part1_component)
    # 将日内反转信号进行排序
    rank_open_minus_close = rank(open_minus_close)

    # 最终因子是两个排序结果的加和
    factor = add(rank_part1, rank_open_minus_close)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
