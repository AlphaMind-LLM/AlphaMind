import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from Deepseekv3.operators import rank, ts_std_dev, ts_corr, ts_delta, sign, adv, multiply, abs

def factor_0214(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_std_dev(vwap, 20))) * rank(abs(ts_corr(ts_delta(high, 1), ts_delta(low, 1), 10))) * rank(ts_corr(sign(ts_delta(close, 1)), adv(vol, 30), 5))
    中文描述: 该创新性因子旨在捕捉在相对低波动性背景下，价格波动幅度（最高价与最低价变化）的同步强度，以及价格变动方向与资金活跃度之间的短期相关性。它由三个部分相乘构成：

    1. **中长期VWAP波动性逆序排名 (左侧部分):** `(-1 * rank(ts_std_dev(vwap, 20)))`。此部分沿用并优化了此前因子的思路，计算过去20天vwap的标准差并进行逆序排名。目标是识别经历较长时期相对平静（低波动）的股票。低波动性可能预示着价格的稳定、在底部区域蓄力或趋势启动前的盘整，通过逆序排名，赋予低波动性股票更高的因子值。

    2. **短期价格波动强度相关性绝对值排名 (中间部分):** `rank(abs(ts_corr(ts_delta(high, 1), ts_delta(low, 1), 10)))`。此部分旨在衡量日内价格波动（最高价变化与最低价变化）的同步性强度。`ts_delta(high, 1)`和`ts_delta(low, 1)`分别捕捉每日最高价和最低价的瞬时变动。当它们之间的相关性绝对值较高时，意味着价格在日内波动过程中，高低点变化趋势相对一致，可能预示着明确的日内波动模式或趋势。对其进行排名，关注那些日内波动结构清晰的股票。

    3. **短期价格方向与资金活跃度相关性排名 (右侧部分):** `rank(ts_corr(sign(ts_delta(close, 1)), adv(vol, 30), 5))`。此部分创新性地结合了价格变动方向与中长期资金活跃度的相关性。`sign(ts_delta(close, 1))`将每日收盘价变化转换为其方向（上涨为正，下跌为负），而`adv(vol, 30)`代表过去30天的平均成交额，衡量中长期资金关注度。计算两者在过去5天内的相关性并排名。正相关性意味着资金活跃度与股价上涨趋势同步，可能支持持续性动量；负相关性则可能预示着价格趋势与资金活跃度之间的背离，或潜在的反转信号。

    **综合描述与应用场景:**
    该因子通过整合中长期低波动性、短期日内价格波动的一致性以及价格方向与资金活跃度的匹配度，旨在识别那些：
    - 处于相对低波动状态，但可能即将启动新趋势的股票。
    - 日内价格波动模式较为明确，显示一定的结构性特征。
    - 并且，其短期价格变动方向与中长期资金活跃度之间存在某种特定关联的股票。高因子值可能意味着股票处于一个稳定期，同时日内价格表现出协同效应，并且价格趋势与资金流向形成有意义的配合，这可能预示着价格的潜在突破或反转机会。

    **应用场景:**
    1. **捕捉趋势启动或反转机会：** 因子值高的股票可能在经历低波动后，内部动量和外部资金活跃度开始形成有利的协同，预示着股价可能即将发生趋势性变化。
    2. **结合日内交易策略：** 中间部分有助于识别日内波动结构清晰的股票，可与日内交易策略结合。
    3. **多因子模型整合：** 作为结合了波动、动量、反转和量价关系的综合因子，可有效丰富多因子模型的维度，提升预测稳健性。

    **参数说明:**
    - `ts_std_dev(vwap, 20)`: 过去20天vwap的标准差，衡量中长期波动性。
    - `ts_delta(high, 1)`: 日最高价变化。
    - `ts_delta(low, 1)`: 日最低价变化。
    - `ts_corr(..., 10)`: 过去10天的相关性。
    - `ts_corr(..., 5)`: 过去5天的相关性。
    - `sign(ts_delta(close, 1))`: 日收盘价变化的方向（±1）。
    - `adv(vol, 30)`: 过去30天平均成交额，衡量中长期资金活跃度。
    - `rank(...)`: 对各个组成部分进行横截面排名，标准化数值范围并赋予影响力。
    - `abs(...)`: 取绝对值，关注相关性强度而非方向。
    """

    # 左侧部分：中长期VWAP波动性逆序排名
    vwap_std_dev = ts_std_dev(data['vwap'], 20)
    neg_rank_vwap_std_dev = -1 * rank(vwap_std_dev)

    # 中间部分：短期价格波动强度相关性绝对值排名
    delta_high = ts_delta(data['high'], 1)
    delta_low = ts_delta(data['low'], 1)
    corr_high_low = ts_corr(delta_high, delta_low, 10)
    rank_abs_corr_high_low = rank(abs(corr_high_low))

    # 右侧部分：短期价格方向与资金活跃度相关性排名
    sign_delta_close = sign(ts_delta(data['close'], 1))
    adv_vol_30 = adv(data['vol'], 30)
    corr_sign_close_adv_vol = ts_corr(sign_delta_close, adv_vol_30, 5)
    rank_corr_sign_close_adv_vol = rank(corr_sign_close_adv_vol)

    # 最终因子计算
    factor = multiply(neg_rank_vwap_std_dev, rank_abs_corr_high_low, rank_corr_sign_close_adv_vol)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
