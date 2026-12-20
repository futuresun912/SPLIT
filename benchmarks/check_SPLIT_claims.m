function results = check_SPLIT_claims(seeds)
%CHECK_SPLIT_CLAIMS Verify solver identities and measure synthetic recovery.
%   r = check_SPLIT_claims(0:4) repeats the designed demo. Each row of r
%   corresponds to a seed. Columns are SPLIT1 classic, SPLIT1 balanced,
%   SPLIT2 classic and SPLIT2 balanced. Use check_SPLIT_claims(0) for CI.
%   This checks structure with known truth, without held-out prediction.
if nargin < 1, seeds = 0:4; end
validateattributes(seeds,{'numeric'},{'vector','nonempty','integer','>=',0,'<',2^32});
oldPath = path;
state = rng;
restorePath = onCleanup(@() path(oldPath)); %#ok<NASGU>
restoreState = onCleanup(@() rng(state)); %#ok<NASGU>
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root,fullfile(root,'utils'));
checkCallbacks();
results = struct([]);
for i = 1:numel(seeds)
    rng(double(seeds(i)),'twister');
    [train,truth] = fixture();
    init = rng;
    for p = 1:2
        for balanced = [false true]
            rng(init);
            o = struct('lambda1',10,'lambda2',1000,'eta',10000,'numK',4, ...
                'flagA',p==2,'flagB',true,'flagRho','line','balance',balanced, ...
                'absTol',1e-5,'nIter',500);
            [theta,s] = SPLIT_train(train.Xl,train.Y,o);
            verifyFit(train,truth,theta,s,o,p);
            r = recover(truth,theta,s);
            r.seed = seeds(i);
            r.p = p;
            r.balanced = balanced;
            r.increases = nnz(diff(s.Fval)>1e-10*max(1,s.Fval(1:end-1)));
            r.rejections = s.rejections;
            r.iterations = s.iterations;
            if isempty(results)
                results = r;
            else
                results(i,2*p-1+double(balanced)) = r;
            end
        end
    end
end
fprintf('SPLIT structural checks passed on %d seed(s).\n',numel(seeds));
for j = 1:4
    col = results(:,j);
    fprintf(['p=%d balance=%d   A F1 %.4f   dominant view %.4f   ' ...
        'task topic %.4f   active rows %.1f   row F1 %.4f   rises %d\n'], ...
        col(1).p,col(1).balanced,mean([col.topicF1]),mean([col.viewAccuracy]), ...
        mean([col.taskAccuracy]),mean([col.active]),mean([col.rowF1]),sum([col.increases]));
end
end

function [train,para] = fixture()
para = struct();
flagRC = false;
flag_design = true;
split_initGenSyn;
[data,target,para] = split_genSyn(para,flagRC);
para.trRt = 1;
para.teRt = 0;
para.vaRt = 0;
para.pctL = 1;
train = splitData(standardize(data),target,para);
end

function verifyFit(train,truth,theta,s,o,p)
% Independent normalized objective, block balance and eliminated penalty.
width = truth.vecD+1;
group = repelem((1:truth.numV)',width(:));
assert(all(s.B(:)>=0) && all(isfinite(theta(:))));
near(s.A.*s.B(group,:),s.W);
near(s.W*s.H,theta);
assert(rank(theta)<=o.numK);
if o.balance
    assert(all(diff(s.Fval)<=0));
    % The post-ridge rescaling balances active topics at fixed Theta.
    m = o.lambda2*sum(s.B.^2,1);
    u = o.eta*sum(s.H.^2,2).';
    active = m>0 & u>0;
    near(m(active),u(active));
end
penalty = 0;
for v = 1:truth.numV
    rows = group==v;
    near(o.lambda2*s.B(v,:).^2,o.lambda1*sum(abs(s.A(rows,:)).^p,1));
    mass = sum(abs(s.W(rows,:)).^p,1);
    penalty = penalty+(1/p+1/2)*o.lambda2^(p/(p+2))*sum((o.lambda1*mass).^(2/(p+2)));
end
near(penalty,o.lambda1/p*sum(abs(s.A(:)).^p)+o.lambda2/2*sum(s.B(:).^2));
f = penalty+o.eta/2*sum(s.H(:).^2);
for t = 1:truth.numT
    z = ([train.Xl{t,:}]/truth.numV)*s.W;
    residual = z*s.H(:,t)-train.Y{t};
    if ~o.balance
        near(z'*(z*s.H(:,t))+o.eta*s.H(:,t),z'*train.Y{t});
    end
    f = f+sum(residual.^2)/2;
end
near(s.Fval(end),f);
end

function r = recover(truth,theta,s)
% Compare support only after excluding the bias added to each view.
raw = true(size(theta,1),1);
raw(cumsum(truth.vecD+1)) = false;
actual = any(truth.W*truth.H~=0,2);
selected = any(theta(raw,:)~=0,2);
r.active = nnz(selected);
r.rowF1 = 2*nnz(selected & actual)/(nnz(actual)+r.active);

% The four synthetic topics can be permuted or negated. Match once by
% absolute W cosine, then reuse the assignment for all three factors.
unit = @(a) bsxfun(@rdivide,a,max(realmin,sqrt(sum(a.^2,1))));
sim = abs(unit(truth.W)'*unit(s.W(raw,:)));
orders = perms(1:truth.numK);
value = zeros(size(orders,1),1);
for i = 1:size(orders,1)
    value(i) = trace(sim(:,orders(i,:)));
end
[best,i] = max(value);
idx = orders(i,:);
r.meanCosine = best/truth.numK;
support = s.A(raw,idx)~=0;
r.topicF1 = 2*nnz(support & truth.A~=0)/(nnz(support)+nnz(truth.A));
r.viewAccuracy = mean(dominant(s.B(:,idx))==dominant(truth.B));
r.taskAccuracy = mean(dominant(abs(s.H(idx,:)))==dominant(abs(truth.H)));
end

function id = dominant(x)
% Zero columns and tied maxima do not count as recovered assignments.
[peak,id] = max(x,[],1);
id(peak==0 | sum(bsxfun(@eq,x,peak),1)>1) = 0;
end

function checkCallbacks()
% A nearly stationary scalar solve can expose roundoff on restart.
x = cos((1:4)');
o = struct('lambda1',.01,'lambda2',1,'eta',1,'numK',1, ...
    'flagB',true,'flagRho','line','absTol',0,'nIter',32, ...
    'balance',true,'checkpoints',1:32);
for p = 1:2
    o.flagA = p==2;
    [w,s] = SPLIT_train({x},{x},o);
    assert(all(diff(s.Fval)<=0) && isequal(s.checkpoints,1:32));
    assert(isequal(w,s.checkpointTheta{end}) && s.rejections<=s.restarts);
    stop = o;
    expected = o;
    expected.nIter = 20;
    expected.checkpoints = [];
    [reference,f] = SPLIT_train({x},{x},expected);
    stop.stopFcn = @(theta,k,factors) k==20 && isequal(theta,reference) ...
        && isequal(factors.A,f.A) && isequal(factors.B,f.B);
    [v,a] = SPLIT_train({x},{x},stop);
    assert(strcmp(a.status,'validation') && isequal(a.checkpoints,1:20));
    assert(isequal(a.Fval,s.Fval(1:20)) && isequal(v,s.checkpointTheta{20}));
    near(v,(a.A.*a.B)*a.H);
end
end

function near(x,y)
assert(isequal(size(x),size(y)) && norm(x(:)-y(:))<=1e-8*max(1,norm(y(:))));
end
