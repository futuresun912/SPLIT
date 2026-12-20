function test_split_balance()
%TEST_SPLIT_BALANCE Check reactivation of a jointly useful view.
savedPath = path;
restore = onCleanup(@() path(savedPath)); %#ok<NASGU>
addpath(fileparts(fileparts(mfilename('fullpath'))));

% D'*y = [25;0] puts the second view at zero in the SVD start. It is
% essential despite its zero marginal correlation, since D*[4;-2] = y.
X = {repmat([1;0;0;-1],25,1),repmat([1;-1;1;-1],25,1)};
Y = {repmat([1;1;-1;-1],25,1)};
D = [X{:}]/2;
o = struct('lambda1',1,'lambda2',1,'eta',1,'numK',1,'flagB',true, ...
    'flagRho','line','nIter',500,'absTol',1e-5,'balance',true);
for p = [1 2]
    o.flagA = p==2;
    old = o;
    old.revive = false;
    [base,s0] = SPLIT_train(X,Y,old);
    assert(base(2)==0 && mean((D*base>=0)==(Y{1}>0))==.75);
    [theta,s] = SPLIT_train(X,Y,o);
    assert(s.revivals==1 && all(sign(D*theta)==Y{1}));
    assert(s.Fval(end)<s0.Fval(end) && all(diff(s.Fval)<=1e-10));
    assert(norm(s.B.^2-abs(s.A).^p)<1e-10);
    f = .5*norm(D*theta-Y{1})^2 + sum(abs(s.A).^p)/p ...
        + .5*(sum(s.B.^2)+s.H^2);
    assert(abs(s.Fval(end)-f)<1e-10);

    % Accept only improving blocks. The second view is now uninformative.
    [t,a] = SPLIT_train({X{1},zeros(100,1)},Y,o);
    assert(t(2)==0 && a.revivals==0);

    % Shared and independent ridge systems with the same task gradients.
    multi = repmat(X,2,1);
    labels = [Y;Y];
    both = o;
    both.shared = true;
    [w,b] = SPLIT_train(multi,labels,both);
    multi{2,1}(101,1) = 0;
    multi{2,2}(101,1) = 0;
    labels{2}(101,1) = 1;
    [z,c] = SPLIT_train(multi,labels,o);
    assert(b.revivals==1 && c.revivals==1 && norm(w-z,'fro')<1e-8);
    assert(abs(c.Fval(end)-b.Fval(end)-.5)<1e-8);

    % One task, one rank-deficient view and one topic.
    [theta,s] = SPLIT_train({zeros(3,1)},{[1;-1;1]},o);
    assert(isscalar(theta) && theta==0 && s.Fval(end)==1.5 && s.revivals==0);
end
disp('SPLIT balance tests passed.');
end
