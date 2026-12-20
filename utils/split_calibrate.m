function [cut,cutF1,acc] = split_calibrate(Y,S,mu)
%SPLIT_CALIBRATE Choose a common threshold rule on validation rows only.
% Y contains signed labels, S raw scores and mu training label means.
% Ties retain the earliest rule.
cuts = [[0;-.1;.1;-.25;.25;-.5;.5;-.75;.75]*std(S,0,1); [.2;.4;.6;.8;1]*mu];
truth = Y>0;
counts = sum(truth,1);
a = zeros(size(cuts,1),1);
f = a;
for j = 1:size(cuts,1)
    pred = bsxfun(@ge,S,cuts(j,:));
    a(j) = mean(pred(:)==truth(:));
    if nargout>1
        f(j) = mean(2*sum(pred & truth,1)./max(1,counts+sum(pred,1)));
    end
end
[acc,i] = max(a);
[~,j] = max(f);
cut = cuts(i,:);
cutF1 = cuts(j,:);
end
