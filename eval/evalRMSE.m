function value = evalRMSE(Ypre,Yte)
%EVALRMSE Mean of per-task root mean squared errors.
n = metricPairs(Ypre,Yte);
values = zeros(n,1);
for t = 1:n
    residual = double(Ypre{t}(:)) - double(Yte{t}(:));
    values(t) = sqrt(mean(residual.^2));
end
value = mean(values);
end
