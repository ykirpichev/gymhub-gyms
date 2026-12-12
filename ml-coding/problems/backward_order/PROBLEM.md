# Run a backward pass in order

A scalar loss ends a tape stored in forward execution order. Trace a fresh backward pass with zero initial gradients. Put the initialization, one reverse iteration, the rest of the loop and the final readout in order.
