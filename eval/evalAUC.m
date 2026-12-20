function value = evalAUC(Yout,Yte)
%EVALAUC Mean per-task ROC AUC. Ignore single-class tasks, NaN if none qualify.
n = metricPairs(Yout,Yte);
values = nan(n,1);
for t = 1:n
    values(t) = scoreAUC(Yte{t},Yout{t});
end
valid = ~isnan(values);
value = NaN;
if any(valid)
    value = mean(values(valid));
end
end
