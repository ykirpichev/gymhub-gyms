The folds come from the devices, once. Balancing whole groups is a scheduling problem; largest first into the least loaded fold is what scikit-learn's `GroupKFold` does too.

The rule compares with the standard error of the *best* degree. On the noisy case degree 3 beats degree 2 by less than the folds disagree, so 2 is the honest choice. In the third case each device has its own offset: splitting by row would hide that offset and promise an error that no new device would see.
