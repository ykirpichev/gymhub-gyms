# A timeout after checkout

A checkout tool records a purchase, then times out before returning. The caller has no cached result. The checkout service supports atomic deduplication by request key.

Which retry plan prevents a second purchase while allowing the first result to be recovered?
