function value = evalAccuracy(Ypre,Yte)
%EVALACCURACY Mean task accuracy for label cells. Positive labels are > 0.
value = classificationMetrics(Ypre,Yte);
end
