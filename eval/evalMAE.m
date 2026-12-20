function value = evalMAE(Ypre,Yte)
%EVALMAE Mean of per-task mean absolute errors.
n = metricPairs(Ypre,Yte);
values = zeros(n,1);
for t = 1:n
    residual = double(Ypre{t}(:)) - double(Yte{t}(:));
    values(t) = mean(abs(residual));
end
value = mean(values);
end
