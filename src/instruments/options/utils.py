from datetime import datetime, timedelta 
# import pandas as pd
# import exchange_calendars as xcals # not supported 

# from typing import Union



###### Utils 

def business_days_between(start_date: datetime, end_date: datetime) -> int:
    """
    Returns the number of working days (Monday-Friday)
    between two dates, inclusive.

    Parameters
    ----------
    start_date : datetime
    end_date   : datetime

    Returns
    -------
    int
        Number of business days.
    """

    if start_date > end_date:
        start_date, end_date = end_date, start_date

    current = start_date.date()
    end = end_date.date()

    business_days = 0

    while current <= end:
        if current.weekday() < 5:      # Monday=0, ..., Friday=4
            business_days += 1
        current += timedelta(days=1)

    return business_days 


# def get_trading_days( start_date: Union[str, date, datetime], end_date: Union[str, date, datetime], market: str = "XNYS") -> pd.DatetimeIndex:
#     """
#     Compute the trading days between two dates for a given market.

#     Parameters
#     ----------
#     start_date : str, date or datetime
#         Initial date (included).

#     end_date : str, date or datetime
#         Final date (included).

#     market : str
#         Exchange MIC code (e.g. XNYS, XNAS, XLON, XMIL).

#     Returns
#     -------
#     pd.DatetimeIndex
#         Trading sessions between start_date and end_date,
#         including both boundaries when they are trading days.
#     """

#     start_date = pd.Timestamp(start_date).normalize()
#     end_date = pd.Timestamp(end_date).normalize()

#     if start_date > end_date:
#         raise ValueError("start_date must be earlier than end_date.")

#     try:
#         calendar = xcals.get_calendar(market)
#     except ValueError:
#         raise ValueError(
#             f"Unknown or unsupported market: {market}. "
#             "Check the available exchange calendars."
#         )

#     trading_days = calendar.sessions_in_range(
#         start_date,
#         end_date
#     )

#     return trading_days
