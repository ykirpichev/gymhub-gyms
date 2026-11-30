#### Approach

A loop over hours that recomputes the participation rate from what is left. Because `p` is re-planned every hour, an
underspend early on raises later participation, which is the feedback that makes this a controller rather than a
fixed plan.

#### Where it fails

The rate is `remaining / remaining forecast`; it corrects for spending more or less than planned **so far**, but it
still believes the forecast for the rest of the day. On a day with twice the traffic, it spends half the budget in the
first hour and has nothing left for the evening. Production pacers fix this with feedback on the error itself (a PI controller on the
spend rate, as in LinkedIn's and others' systems), short-horizon re-forecasting, and smoothing so that participation
does not oscillate.

#### Why pacing is an ML-system topic

Pacing changes which auctions a campaign enters, which changes the data the CTR model is trained on and the prices
other advertisers pay. In an ads design answer, naming the pacing loop next to the auction and the CTR model shows you
see the whole system.
