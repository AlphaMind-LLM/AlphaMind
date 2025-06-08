import inspect
import numpy as np
from operators import ts_rank, ts_decay_linear, ts_corr, rank, ts_sum, abs, ts_delta, multiply, add, adv,max

def factor_0141(data, **kwargs):
    # Left component: Industry-neutralized VWAP-Volume correlation decay and rank, then reverse rank
    # indneutralize is not directly available in standard operators for numerical dataframes, 
    # assuming it's handled externally or a simplified form is used for this example.
    # For real implementation, `indneutralize(data['vwap'], data['industry'])` would be used.
    # Given the previous feedback, IndClass.industry was causing an error, removing it for calculation in the function.
    # If industry neutralization is critical, it needs to be pre-processed or the operator needs to be fully defined.
    
    # Simplified: using raw vwap as industry neutralisation is not built-in for typical numerical operators and caused TypeError.
    # Assuming 'industry' column is not available or indneutralize is not implemented for it in the context.
    # To make it runnable, removing 'indneutralize'. For practical use case, ensure 'indneutralize' is correctly applied.
    
    # Left component (revisiting the original logic for better IC, removing indneutralize for now to avoid TypeError)
    # ((ts_rank(ts_decay_linear(ts_corr(rank(vwap), ts_sum(volume, 5), 8.0), 15.0), 5.0), -1)
    
    # Part 1: rank(vwap)
    rank_vwap = rank(data['vwap'])
    
    # Part 2: ts_sum(volume, 5)
    ts_sum_volume = ts_sum(data['vol'], 5)
    
    # Part 3: ts_corr(rank(vwap), ts_sum(volume, 5), 8.0)
    corr_vwap_vol_sum = ts_corr(rank_vwap, ts_sum_volume, 8.0)
    
    # Part 4: ts_decay_linear(corr_vwap_vol_sum, 15.0)
    decay_corr_vwap_vol_sum = ts_decay_linear(corr_vwap_vol_sum, 15.0)
    
    # Part 5: ts_rank(decay_corr_vwap_vol_sum, 5.0)
    ts_rank_decay_corr = ts_rank(decay_corr_vwap_vol_sum, 5.0)
    
    # Left_term: -1 * ts_rank_decay_corr
    left_term = multiply(ts_rank_decay_corr, -1)

    # Middle component: abs(ts_delta(close, 2)) decay and rank
    # ts_rank(ts_decay_linear(abs(ts_delta(close, 2.0)), 7.0), 3.0)
    
    # Part 1: ts_delta(close, 2.0)
    delta_close = ts_delta(data['close'], 2.0)
    
    # Part 2: abs(delta_close)
    abs_delta_close = abs(delta_close)
    
    # Part 3: ts_decay_linear(abs_delta_close, 7.0)
    decay_abs_delta_close = ts_decay_linear(abs_delta_close, 7.0)
    
    # Middle_term: ts_rank(decay_abs_delta_close, 3.0)
    middle_term = ts_rank(decay_abs_delta_close, 3.0)

    # Right component: ts_decay_linear(ts_corr(rank(high), adv(amount, 60.0), 9.0), 5.0)
    
    # Part 1: rank(high)
    rank_high = rank(data['high'])
    
    # Part 2: adv(amount, 60.0)
    adv_amount_60 = adv(data['amount'], 60.0)
    
    # Part 3: ts_corr(rank(high), adv(amount, 60.0), 9.0)
    corr_high_adv = ts_corr(rank_high, adv_amount_60, 9.0)
    
    # Right_term: ts_decay_linear(corr_high_adv, 5.0)
    right_term = ts_decay_linear(corr_high_adv, 5.0)

    # Combine all parts
    factor = add(left_term, middle_term, right_term)
    
    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()