A new user gets the overall mean, so the adjustment is zero for them: they neither help nor bias.

The third case shows why `θ` is computed within arms. Arm 1 happens to have larger `before` values *and* a large effect. A pooled regression would explain the effect as "people who spent more before".

CUPED is linear regression of the outcome on the arm and the covariate, and the third number here is the arm's coefficient. Once you see that, more covariates, or a model's prediction as the covariate, are natural extensions.
