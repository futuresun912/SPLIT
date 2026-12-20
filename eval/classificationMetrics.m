function [accuracy,macroF1,microF1] = classificationMetrics(Ypre,Yte)
%CLASSIFICATIONMETRICS Count positives once across each pair of label vectors.
n = metricPairs(Ypre,Yte);
correct = zeros(n,1);
tp = zeros(n,1);
den = zeros(n,1);
for t = 1:n
    predicted = Ypre{t}(:) > 0;
    positive = Yte{t}(:) > 0;
    correct(t) = mean(predicted == positive);
    tp(t) = nnz(predicted & positive);
    den(t) = nnz(predicted) + nnz(positive);
end
accuracy = mean(correct);
% F1 is zero when both the prediction and the target have no positives.
macroF1 = mean(2*tp./max(1,den));
microF1 = 2*sum(tp)/max(1,sum(den));
end
