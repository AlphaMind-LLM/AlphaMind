import inspect
import numpy as np
from operators import ts_rank, ts_decay_linear, ts_delta, multiply, divide, log, ts_std_dev, abs, subtract, ts_max

def factor_0290(data, **kwargs):
    """
    数学表达式: subtract(multiply(ts_rank(ts_decay_linear(ts_delta(vwap, 5), 10), 15), ts_rank(divide(log(volume), ts_std_dev(returns, 10)), 7)), ts_max(divide(abs(open - close), ts_std_dev(high - low, 12)), 5))
    中文描述: 本创新因子旨在捕捉价格动量、成交量活跃度、波动率规避和日内反转的复合信号。它结合了多个参考因子的核心思想，并引入了新的逻辑和元素。

    - **第一部分 (动量与流动性加权)**：首先，计算过去5天VWAP的差分，并进行10日的线性衰减，赋予近期VWAP变化更高的权重，以捕捉短期趋势。然后，对衰减后的VWAP差分进行15日的时间序列排名，得到一个衡量价格动量的指标。同时，计算成交量的自然对数与过去10日收益率标准差的比率，对成交量进行平滑处理并纳入波动率规避的考量，即在波动较低时赋予相同成交量更高的权重，随后对该比率进行7日时间序列排名。这两部分相乘，形成一个综合了近期价格动量、流动性和波动率规避的指标。
    - **第二部分 (日内反转与波动率标准化)**：计算当日开盘价与收盘价绝对差值（反映日内波动幅度），并除以过去12日最高价与最低价之差的标准差（对日内波动进行标准化，使其更具可比性，规避异常大或小的日内波动）。接着，在过去5天内找到这个标准化日内波动的最大值，用于捕捉近期较大的日内反转信号。
    - **最终因子**：将第一部分（动量与流动性加权）减去第二部分（日内反转与波动率标准化），旨在识别那些具有持续动量但同时显示出近期日内反转迹象的股票。因子值越高，可能预示着股票在持续的趋势中存在较好的流动性和较低的波动性，且日内反转信号较弱，可能适合趋势跟踪；因子值越低，可能暗示日内反弹/下跌动能较强，可能适合反转策略。

    **应用场景**：
    1. **趋势增强与反转考量**：因子值高可能指示趋势延续性，同时考虑日内波动，避免过度追涨杀跌。
    2. **多频策略融合**：结合了日度价格动量和日内波动信息，为多周期策略提供信号。
    3. **综合风险度量**：通过引入收益率标准差和日内波动标准化，一定程度上考量了风险。
    """

    # 参考 factor_0025, factor_0214, factor_0161, factor_0117

    # --- 第一部分：价格动量与流动性加权 ---
    # 1. 计算 ts_delta(vwap, 5) - 参考 factor_0214 的 vwap - close 差分，这里直接关注vwap变化
    delta_vwap = ts_delta(data['vwap'], 5)

    # 2. 计算 ts_decay_linear(delta_vwap, 10) - 参考 factor_0161 的 ts_decay_linear(vwap, 10)，这里应用于delta_vwap
    decay_linear_delta_vwap = ts_decay_linear(delta_vwap, 10)

    # 3. 计算 ts_rank(decay_linear_delta_vwap, 15) - 对衰减后的动量进行排名，作为动量强度指标
    rank_price_momentum = ts_rank(decay_linear_delta_vwap, 15)

    # 4. 计算 log(volume) - 参考 factor_0161 对成交量的平滑处理
    log_volume = log(data['vol'])

    # 5. 计算 ts_std_dev(returns, 10) - 引入收益率波动率作为规避高波动性的考量，类似于 factor_0214 对abs(returns)的处理
    returns_std_dev = ts_std_dev(data['returns'], 10)

    # 6. 计算 divide(log(volume), returns_std_dev) - 成交量与波动率的比率，高波动率时降低成交量的权重
    volume_volatility_ratio = divide(log_volume, returns_std_dev)

    # 7. 计算 ts_rank(volume_volatility_ratio, 7) - 对这个比率进行排名
    rank_volume_volatility = ts_rank(volume_volatility_ratio, 7)

    # 8. 第一部分乘积：multiply(rank_price_momentum, rank_volume_volatility)
    part1 = multiply(rank_price_momentum, rank_volume_volatility)

    # --- 第二部分：日内反转与标准化波动率 ---
    # 9. 计算 abs(open - close) - 参考 factor_0117 的日内波动
    intraday_range = abs(data['open'] - data['close'])

    # 10. 计算 (high - low) 的12日标准差 - 新引入的标准化波动率，规避异常值影响
    daily_range_std_dev = ts_std_dev(subtract(data['high'], data['low']), 12)

    # 11. 计算 divide(intraday_range, daily_range_std_dev) - 标准化日内波动，避免绝对值大小的偏置
    normalized_intraday_range = divide(intraday_range, daily_range_std_dev)

    # 12. 计算 ts_max(normalized_intraday_range, 5) - 在近5天内找到最大的标准化日内波动，捕捉近期反转信号
    part2 = ts_max(normalized_intraday_range, 5)

    # 13. 最终因子表达式: subtract(part1, part2)
    factor = subtract(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
