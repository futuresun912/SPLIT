function [data,test] = standardize(data,test)
%STANDARDIZE Scale each task-view using its training rows and add a bias.
% The optional second input uses exactly the same transformation.
if nargin < 2
    test = [];
elseif ~isequal(size(data),size(test))
    error('SPLIT:Views','Training and test cells must have matching sizes.');
end
for i = 1:numel(data)
    x = double(data{i});
    if isempty(x)
        error('SPLIT:Training','Training views must contain data.');
    end
    mu = mean(x,1);
    sigma = std(x,0,1);
    % A constant training feature carries no information, even if it
    % takes other values in the test set.
    sigma(max(x,[],1) == min(x,[],1) | sigma == 0) = Inf;
    data{i} = transform(x,mu,sigma);
    if nargin == 2
        test{i} = transform(double(test{i}),mu,sigma);
    end
end
end

function z = transform(x,mu,sigma)
if size(x,2) ~= numel(mu)
    error('SPLIT:Width','Training and test feature counts must match.');
end
z = bsxfun(@rdivide,bsxfun(@minus,x,mu),sigma);
z = [z,ones(size(x,1),1)];
end
