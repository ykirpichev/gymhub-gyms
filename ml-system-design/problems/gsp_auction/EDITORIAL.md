#### Approach

Filter by reserve, sort by expected value per impression, then walk the slots. Each winner's price is the bid that
would exactly tie it with the next ad: `bid × pctr_s = bid' × pctr'`. Because the next ad's eCPM is never higher, the
price never exceeds the winner's bid.

#### What it teaches about the model

The price is a ratio of two predictions. If the model over-predicts ad `s`'s CTR by 20%, ad `s` ranks higher **and**
pays less per click; the advertiser below pays for the error. That is why ads teams obsess over per-advertiser and
per-segment calibration, not only AUC.

#### Beyond GSP

VCG charges each winner the externality it imposes and is truthful, but is harder to explain and yields less revenue
in practice. Many display exchanges moved to first-price auctions with bid shading done by the buyers' own models.
Production auctions also add quality scores, reserve prices per segment, and boosts for user experience.
