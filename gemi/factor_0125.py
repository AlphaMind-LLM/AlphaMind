import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import ts_delay, ts_delta, ts_sum, abs, divide, add, subtract, multiply

def factor_0125(data, **kwargs):
    """
    数学表达式: ((ts_delta(close, 1) < 0 && ts_delta(close, 2) < 0 && ts_delta(close, 3) < 0) ? (ts_delay(abs(close - ts_delay(close, 1)), 1) + ts_delay(abs(close - ts_delay(close, 2)), 2) + ts_delay(abs(close - ts_delay(close, 3)), 3)) : ((ts_delta(close, 1) > 0 && ts_delta(close, 2) > 0 && ts_delta(close, 3) > 0) ? (ts_delay(volume, 1) / ts_sum(volume, 5) - ts_delay(volume, 2) / ts_sum(volume, 10)) : 0))
    中文描述: 该因子旨在捕捉股价在连续下跌或连续上涨后动能衰减和成交量变化的关系。如果过去三天收盘价连续下跌（ts_delta < 0），则计算前三天每日价格绝对变化量的加总，表示下跌动能的累计；如果过去三天收盘价连续上涨（ts_delta > 0），则计算前一日成交量占过去5日总成交量的比例减去前两日成交量占过去10日总成交量的比例，用以衡量上涨动能的成交量变化势头。其他情况下因子值为0。该因子尝试结合趋势判断、动量衰减和成交量变化来预测短期股价潜在的反转或趋势的延续性。

    因子应用场景：
    1. 短线反转/回调预测：当股价连续下跌时，因子值表征下跌的累积动能，较高值可能预示超跌反弹；当股价连续上涨时，因子值表征成交量动能变化，若为负可能预示上涨动能衰减，存在回调风险。
    2. 辅助趋势判断：结合股价自身的趋势，因子值可作为判断当前趋势是否面临转折的辅助信号。
    3. 量价协同分析：该因子结合了价格变化和成交量信息，更全面地反映市场状态。
    """

    # 计算每日收盘价变化量
    delta_close_1 = ts_delta(data['close'], 1)
    delta_close_2 = ts_delta(data['close'], 2)
    delta_close_3 = ts_delta(data['close'], 3)

    # 计算过去N日收盘价的绝对变化量
    abs_close_diff_1 = abs(subtract(data['close'], ts_delay(data['close'], 1)))
    abs_close_diff_2 = abs(subtract(data['close'], ts_delay(data['close'], 2)))
    abs_close_diff_3 = abs(subtract(data['close'], ts_delay(data['close'], 3)))

    # 延迟绝对变化量
    delayed_abs_close_diff_1 = ts_delay(abs_close_diff_1, 1)
    delayed_abs_close_diff_2 = ts_delay(abs_close_diff_2, 2)
    delayed_abs_close_diff_3 = ts_delay(abs_close_diff_3, 3)

    # 计算成交量相关指标
    ts_sum_volume_5 = ts_sum(data['vol'], 5)
    ts_sum_volume_10 = ts_sum(data['vol'], 10)

    delayed_volume_1 = ts_delay(data['vol'], 1)
    delayed_volume_2 = ts_delay(data['vol'], 2)

    # 初始化因子列
    factor = data['close'].copy() * 0.0 # 使用一个pandas Series进行初始化，保证索引一致且为浮点数

    # 逐行判断并计算因子值
    # 使用 .loc 进行条件赋值以避免SettingWithCopyWarning
    # 连续下跌条件
    condition_down = (delta_close_1 < 0) & (delta_close_2 < 0) & (delta_close_3 < 0)
    factor.loc[condition_down] = add(add(delayed_abs_close_diff_1.loc[condition_down], delayed_abs_close_diff_2.loc[condition_down]), delayed_abs_close_diff_3.loc[condition_down])

    # 连续上涨条件
    condition_up = (delta_close_1 > 0) & (delta_close_2 > 0) & (delta_close_3 > 0)
    # 防止除以零
    volume_ratio_1 = divide(delayed_volume_1.loc[condition_up], ts_sum_volume_5.loc[condition_up].replace(0, float('nan')))
    volume_ratio_2 = divide(delayed_volume_2.loc[condition_up], ts_sum_volume_10.loc[condition_up].replace(0, float('nan')))
    factor.loc[condition_up] = subtract(volume_ratio_1, volume_ratio_2)

    # 其他情况为0，由于初始化为0，无需额外处理

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()