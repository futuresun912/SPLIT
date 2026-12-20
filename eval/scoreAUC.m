function auc = scoreAUC(category,posterior)
%SCOREAUC Binary ROC AUC for positive labels > 0, NaN for a single class.
% Scores are ordered from low to high. Tied pairs receive half credit.
% Based on the rank statistic in the original routine by Ben Hamner.
metricPairs({posterior},{category});
positive = category(:) > 0;
p = nnz(positive);
q = numel(positive) - p;
if p == 0 || q == 0
    auc = NaN;
    return
end
[s,order] = sort(full(posterior(:)));
last = [find(s(2:end) ~= s(1:end-1)); numel(s)];
% A positive beats all negatives below its group of equal scores.
cumulative = cumsum(positive(order));
pos = diff([0; cumulative(last)]);
neg = diff([0; last]) - pos;
auc = sum(pos.*(cumsum(neg) - 0.5*neg))/(p*q);
end
