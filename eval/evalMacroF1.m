function value = evalMacroF1(Ypre,Yte)
%EVALMACROF1 Mean positive-class F1 over tasks, with zero for an empty denominator.
[~,value] = classificationMetrics(Ypre,Yte);
end
