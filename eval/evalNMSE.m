function value = evalNMSE(Ypre,Yte)
%EVALNMSE Mean of MSE / abs(mean(prediction)*mean(target)) over tasks.
% The legacy normalization is undefined if either mean is zero.
n = metricPairs(Ypre,Yte);
values = nan(n,1);
for t = 1:n
    p = double(Ypre{t}(:));
    y = double(Yte{t}(:));
    scale = abs(mean(p)*mean(y));
    if scale > 0
        values(t) = mean((p-y).^2)/scale;
    end
end
value = mean(values);
end
