function test_warm_proxy()
%TEST_WARM_PROXY Verify ridge and approximate lasso seeds without toolboxes.
root = fileparts(fileparts(mfilename('fullpath')));
oldPath = path;
restore = onCleanup(@() path(oldPath)); %#ok<NASGU>
addpath(root,fullfile(root,'utils'));
assert(isempty(warm_proxy([],[],'cold')));
for kind = {'ridge','lasso'}
    [a,s] = warm_proxy(zeros(3,5),ones(3,2),kind{1});
    assert(isequal(a,zeros(5,2)) && s.iterations==0);
end

% Tall and wide designs, two responses, plus mixed numeric classes.
D0 = [1 2;3 1;4 0;2 1];
for sample = {D0,D0'}
    D = sample{1};
    Y = D(:,1)*[1 -1];
    scale = sum(D(:).^2)/min(size(D));
    [a,s] = warm_proxy(single(D),int8(Y),'ridge');
    target = (D'*D+.1*scale*eye(size(D,2)))\(D'*Y);
    assert(isa(a,'double') && norm(a-target,'fro')<1e-12);
    assert(s.lambda==.1*scale && s.alpha==0);
    [a,s] = warm_proxy(D,Y,'lasso');
    assert(s.iterations==32 && s.step==2^(-s.backtracks)/scale);
    assert(.5*norm(D*a-Y,'fro')^2+s.alpha*sum(abs(a(:))) < .5*norm(Y,'fro')^2);
end

% With orthonormal columns soft thresholding is the exact lasso solution.
Y = [1 .02;-2 .5;.05 0];
[a,s] = warm_proxy(eye(3),Y,'lasso');
assert(norm(a-sign(Y).*max(0,abs(Y)-.06),'fro')<1e-12);
assert(s.alpha==.06 && s.step==1 && s.backtracks==0);

% Repeated columns give a curvature three times the initial estimate.
D = [1 1 1;zeros(2,3)];
[a,s] = warm_proxy(sparse(D),[1;0;0],'lasso');
assert(s.backtracks>=2 && s.step==2^(-s.backtracks));
assert(abs(sum(a)-.97)<1e-8);
for test = {@() warm_proxy(D,[1;2],'ridge'), ...
        @() warm_proxy(D,[1;2;NaN],'lasso'), @() warm_proxy(D,Y,'bad')}
    failed = false;
    try
        test{1}();
    catch err
        failed = any(strcmp(err.identifier,{'warm_proxy:Data','warm_proxy:Kind'}));
    end
    assert(failed);
end
disp('Training-only proxy checks passed.');
end
