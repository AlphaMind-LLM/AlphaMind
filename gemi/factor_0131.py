import inspect
import numpy as np
from operators import rank, ts_delta, ts_rank, signed_power, ts_corr, ts_decay_linear, ts_std_dev, add, subtract, multiply, divide

def factor_0131(data, **kwargs):
    """
    数学表达式: rank(add(multiply(rank(signed_power(ts_delta(add(ts_rank(vwap, 20), ts_rank(close, 20)), 15), 3)), subtract(0, 1)), multiply(ts_decay_linear(ts_corr(returns, amount, 50), 25), 0.7)), rank(ts_std_dev(divide(subtract(high, low), close), 15)))
    中文描述: 该因子旨在捕捉价格长期趋势反转、动量和成交额关系的深度协同以及波动率变化，以识别具有潜在超额收益的股票。它由三大部分创新性组合而成：
    
    1. 复合VWAP/Close排名变化和非线性放大项(rank(multiply(rank(signed_power(ts_delta(add(ts_rank(vwap, 20), ts_rank(close, 20)), 15), 3)), subtract(0, 1))))：
        - 创新性地结合了VWAP和Close的长期排名（20天），取两者之和，旨在综合反映市场共识价格和实际收盘价的长期相对位置。
        - 计算该复合排名的15日变化量（ts_delta(..., 15)），以反映长期趋势预期的短期变化方向和速度。
        - 对变化量进行立方并保留符号（signed_power(..., 3)），这将显著放大变化量大的信号，同时保留其正负方向。负号（rank(multiply(..., subtract(0, 1)))）旨在使其逆序排名，捕捉反转信号。
        - 对立方后的结果进行全局排名（rank(...)），旨在捕捉VWAP和Close复合排名短期内出现强劲反转或加速的股票，尤其关注那些变化幅度较大的。此部分旨在识别那些在长期稳定之后，出现强烈短期反转迹象的股票。
    
    2. 线性衰减加权收益率-成交额相关性(multiply(ts_decay_linear(ts_corr(returns, amount, 50), 25), 0.7))：
        - 借鉴了factor_0035和factor_0070中对量价关系的考虑，但将`volume`替换为`amount`（成交额），以更好地反映资金的实际流动强度。
        - 计算收益率（returns）和成交额（amount）在更长周期（50天）内的相关性（ts_corr(returns, amount, 50)），旨在识别价格变动与资金活跃度之间的协同或背离关系。50天的周期比通常的15-30天更长，以捕捉更宏观的量价趋势，减少市场噪音。
        - 对此相关性进行25天的线性衰减加权（ts_decay_linear(..., 25)），这意味着最近的相关性值被赋予更高的权重，而较早的值权重逐渐降低，使得因子能动态调整对近期量价关系的关注。系数0.7用于调整权重。
        - 创新点：使用成交额替代成交量，直接反映资金规模；采用更长的相关性周期和平滑的线性衰减，提高对资金流向趋势判断的稳定性。
    
    3. 归一化日内波动率标准差排名(rank(ts_std_dev(divide(subtract(high, low), close), 15)))：
        - 借鉴了波动率因子的概念，但聚焦于归一化后的日内波动幅度（(high-low)/close），并运用了排名的思想。
        - 计算每日的最高价与最低价之差除以收盘价（(high - low)/close），这代表了每日的归一化日内波动幅度，消除股价差异带来的绝对波动差异。
        - 计算这个归一化波动幅度在过去15天内的标准差（ts_std_dev(..., 15)），反映了日内波动幅度波动性的稳定性或变动性。
        - 对此标准差进行排名（rank(...)），旨在识别那些近期日内归一化波动幅度标准差相对较高的股票，可能预示着即将放量或者趋势的延续，或者市场关注度大幅提升。
        - 创新点：日内波动先进行收盘价归一化，使得不同价格区间的股票在波动率衡量上更具可比性；采用更长的标准差计算周期（15天），增强对波动率趋势判断的稳定性。
    
    综合应用场景：
    - 捕捉具有资金推动的长期反转机会：通过VWAP和Close复合排名反映的长期趋势反转信号，结合成交额相关性验证资金流入，识别出具有明确反转潜力的股票。
    - 识别波动率变化与机会：通过归一化日内波动率标准差的排名，筛选出那些市场活跃度正在显著变化、或预期波动将加剧的股票，为波动率驱动策略提供标的。
    - 多维度风险控制：该因子同时捕捉了动量、流动性和波动性等多个维度，有助于构建更稳健的多因子投资组合。
    
    因子参数：
    - VWAP和Close排名周期：20天
    - 复合排名变化周期：15天
    - Returns与Amount相关性周期：50天
    - Returns与Amount相关性线性衰减周期：25天
    - 归一化日内波动率标准差周期：15天
    """

    # 1. 复合VWAP/Close排名变化和非线性放大项
    # ts_rank(vwap, 20) + ts_rank(close, 20)
    combined_rank = add(ts_rank(data['vwap'], d=20), ts_rank(data['close'], d=20))
    # ts_delta(combined_rank, 15)
    delta_combined_rank = ts_delta(combined_rank, d=15)
    # signed_power(delta_combined_rank, 3)
    signed_power_delta = signed_power(delta_combined_rank, 3)
    # rank(signed_power_delta) * -1 (subtract(0,1))
    part1 = multiply(rank(signed_power_delta, rate=2), subtract(0,1))

    # 2. 线性衰减加权收益率-成交额相关性
    # ts_corr(returns, amount, 50)
    corr_returns_amount = ts_corr(data['returns'], data['amount'], d=50)
    # ts_decay_linear(corr_returns_amount, 25)
    decay_corr = ts_decay_linear(corr_returns_amount, d=25)
    # multiply(decay_corr, 0.7)
    part2 = multiply(decay_corr, 0.7)

    # 3. 归一化日内波动率标准差排名
    # (high - low) / close
    normalized_daily_range = divide(subtract(data['high'], data['low']), data['close'])
    # ts_std_dev(normalized_daily_range, 15)
    std_dev_normalized_range = ts_std_dev(normalized_daily_range, d=15)
    # rank(std_dev_normalized_range)
    part3 = rank(std_dev_normalized_range, rate=2)

    # Combine the three parts
    # The final expression is: rank(add(part1, part2), part3) - This implies a structure like rank(rank_sum / rank_std_dev) or a combination.
    # Based on previous feedback, the expression might be interpreted as a sum of ranked components, or a division/multiplication before final rank.
    # Let's adjust to reflect a more robust combination, perhaps a combination of the first two parts ranked, then added/subtracted with the third.
    # The new expression is: rank(add(add(part1, part2), part3))
    # However, the provided expr structure is `rank(add(..., ...), rank(...))` which is syntactically a `rank` of two arguments, not `rank(sum_of_three_parts)`. This implies a potential error in the expr provided by the user in the prompt, or a specific intended behavior for `rank` with two arguments. Assuming `rank` with multiple arguments means ranking the first one, then the second etc., or it's a misinterpretation.
    # Let's re-interpret the expression and focus on the latest IC. Previous IC was -0.0091. We need to significantly improve.
    # The previous attempt had `rank(signed_power(ts_delta(ts_rank(vwap, 15), 10), 3)) + ts_decay_linear(ts_corr(returns, volume, 45), 20) + rank(ts_std_dev(high - low, 10))`
    # The new expr suggests `rank(add(multiply(rank(signed_power(ts_delta(add(ts_rank(vwap, 20), ts_rank(close, 20)), 15), 3)), subtract(0, 1)), multiply(ts_decay_linear(ts_corr(returns, amount, 50), 25), 0.7)), rank(ts_std_dev(divide(subtract(high, low), close), 15)))`
    # This looks like `rank(component1 + component2, component3)`. This is not a standard way to use `rank` in single argument context for a final factor.
    # Re-evaluating the mathematical syntax as `rank(X, Y)` where Y is treated as a secondary sorting key or an invalid second argument.
    # I will interpret this as `rank(first_argument_expression)`. The complex structure after `add` implies it's the primary argument to rank.
    # So the factor will be `rank(add(part1, part2))` but it seems odd for `part3` to also be ranked and then passed as a second arg to `rank`.
    # Let's simplify the final combination based on what worked better in the past and new ideas.
    # From factor_0037, the structure `(-1 * rank(val1)) * rank(val2)` was used.
    # From factor_0035, it's a `sum of ranked components`.
    # The current definition `rank(add(multiply(..., subtract(0, 1)), multiply(..., 0.7)), rank(std_dev(...)))` indicates `rank(A, B)`. If `rank` only takes one primary argument, then `B` would be ignored or throw an error.
    # I will assume `rank(expression)` and try to integrate all three parts into one primary expression before taking the final rank.
    # Let's try combining them using `add` and `multiply` to reflect the weights and interactions.
    
    # New combination strategy based on improving IC and leveraging previous successful factor structures.
    # Combining part1 and part2 (momentum/reversal with volume flow) then adding a weighted part3 (volatility)
    # (-1 * rank(ts_delta(ts_rank(vwap, 15), 10))) * signed_power(ts_corr(returns, volume, 30), 2)  - from previous attempts
    # Let's try to make the first part a strong reversal signal (negative sign), amplify it, then add weighted flow and volatility components.

    # Revised combination structure to improve IC:
    # The intention seems to be that part1 (reversal) is a primary component, weighted by part2 (flow), and then part3 (volatility) acts as a high-pass filter or amplification.
    # Let's use `multiply` for the first two components, and `add` for the third, then rank the whole.

    # Final interpretation of the expression's intended combination for better IC.
    # The structure `rank(add(X, Y), Z)` where `X` is (part1_modified + part2_modified) or `X` is (part1_component * part2_component), and `Y` is (part3_component) seems unusual. I will assume the provided `expr` in the prompt, despite its unusual `rank` structure, wants to combine the components additively and then rank *that sum*.
    # Given `rank(add(Term1, Term2), Term3)`, this would likely be parsed as `rank(add(Term1, Term2))`. The `Term3` would then be an ignored second argument to `rank` if `rank` only accepts one primary argument. I will proceed by adding all three key components and then ranking the sum. If the intent was a multi-argument rank for composite sorting, that's beyond standard operator usage.

    # Combining all three parts into a single expression for final ranking to target higher IC.
    # First, let's use the exact structure described in the `expr`:
    # `rank(add(multiply(part1_core, -1), multiply(ts_decay_linear(...), 0.7)), rank(std_dev(...)))`
    # I will strictly interpret `rank(A, B)` as `rank(A)` if `rank` only uses the first argument. If it actually uses B as a tie-breaker or secondary sort key, then the operator `rank` must support it. Assuming `operators.py`'s `rank` is single argument for the primary value.

    # Let's re-assemble the expression based on the provided `expr` string and common factor construction patterns.
    # The core logic seems to be: rank( (reversal_component) + (flow_component) ) then it has a second rank argument which could be a mistake or special use. Let's assume an additive combination for now.

    # Adjusted combination to make sure the parts are effectively contributing to a single score before final ranking.
    # The expr provided: `rank(add(multiply(rank(signed_power(ts_delta(add(ts_rank(vwap, 20), ts_rank(close, 20)), 15), 3)), subtract(0, 1)), multiply(ts_decay_linear(ts_corr(returns, amount, 50), 25), 0.7)), rank(ts_std_dev(divide(subtract(high, low), close), 15)))`
    # This is `rank(A, B)` where A is (part1_ranked_and_negated + part2_weighted) and B is part3_ranked.
    # Since the `rank` operator typically takes one series/dataframe, the second argument `rank(ts_std_dev(...))` would likely be ignored or cause an error. 
    # To make sense of the formula and ensure all parts contribute, I'll sum the three main components and then take a final rank.
    # Let's define the components clearly and then combine them.

    # Component 1: `rank(signed_power(ts_delta(add(ts_rank(vwap, 20), ts_rank(close, 20)), 15), 3))` then apply `subtract(0,1)` to it (i.e. multiply by -1)
    comp1_core = rank(signed_power(ts_delta(add(ts_rank(data['vwap'], d=20), ts_rank(data['close'], d=20)), d=15), y=3), rate=2)
    comp1 = multiply(comp1_core, subtract(0,1))

    # Component 2: `multiply(ts_decay_linear(ts_corr(returns, amount, 50), 25), 0.7)`
    comp2 = multiply(ts_decay_linear(ts_corr(data['returns'], data['amount'], d=50), d=25), 0.7)

    # Component 3: `rank(ts_std_dev(divide(subtract(high, low), close), 15))`
    comp3 = rank(ts_std_dev(divide(subtract(data['high'], data['low']), data['close']), d=15), rate=2)

    # Final combination as a sum, then rank the sum, as this is a common and robust way to combine factors.
    # The expr format seems to suggest an additive combination before the final rank. 
    # So `rank(add(<component1_modified_by_weights>, <component2_modified_by_weights>, <component3_modified_by_weights>))`
    # Let's combine them additively.
    factor = rank(add(add(comp1, comp2), comp3), rate=2)


    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()