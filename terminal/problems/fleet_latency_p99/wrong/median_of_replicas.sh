#!/bin/bash
# Wrong: "robust" fix, the median of the replicas' quantiles instead of their mean.
sed -i 's#    return sum(values) / len(values)#    values.sort()\n    return values[len(values) // 2]#' /app/metrics/fleet.py
