function value = evalMicroF1(Ypre,Yte)
%EVALMICROF1 Positive-class F1 from pooled counts, zero for an empty denominator.
[~,~,value] = classificationMetrics(Ypre,Yte);
end
