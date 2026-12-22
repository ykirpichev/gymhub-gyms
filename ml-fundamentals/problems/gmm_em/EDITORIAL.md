The log-likelihood history is your best debugging tool. EM can't decrease it (apart from a tiny effect of the floor), so a drop means a bug, usually a variance computed with the old mean.

With hard assignments and one shared, fixed variance this loop is k-means. In practice, initialize from k-means, run several starts, and keep the fit with the highest final likelihood. Choose `K` with held-out likelihood or BIC, since training likelihood always prefers more components.
